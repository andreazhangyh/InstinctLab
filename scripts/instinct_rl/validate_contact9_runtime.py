"""Actual-simulator gates for the capture robot, AMP transitions and PPO updates."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import traceback


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def run(args, report):
    import gymnasium as gym
    import numpy as np
    import torch
    import instinctlab.tasks
    from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
    from instinct_rl.runners import OnPolicyRunner
    from isaaclab.utils.io import dump_yaml
    from instinctlab.assets.unitree_g1_contact9_capture import G1_CONTACT9_CAPTURE_USD_PATH
    from instinctlab.utils.contact9_features import build_amp_window

    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    env = gym.make(args.task, cfg=cfg)
    raw = env.unwrapped
    wrapper = InstinctRlVecEnvWrapper(env)
    report['phase'] = 'loaded'
    robot = raw.scene['robot']
    expected_width = 2830 if cfg.contact9_include_wrench else 670
    require(Path(robot.cfg.spawn.usd_path).resolve() == G1_CONTACT9_CAPTURE_USD_PATH, 'Wrong robot asset')
    require(robot.num_bodies == 48 and robot.root_physx_view.max_shapes == 49, 'Capture body/shape layout differs')
    require(raw.cfg.decimation == 4 and raw.physics_dt == .005, 'Changed source simulation clock')
    require(raw.cfg.curriculum.terrain_levels is None, 'Terrain curriculum must remain disabled')
    require(raw.contact9_expert.num_windows == 997, 'Unexpected expert window coverage')
    obs, info = wrapper.get_observations()
    require(info['observations']['amp_policy'].shape == (args.num_envs, expected_width), 'Wrong online AMP shape')
    require(info['observations']['amp_reference'].shape == (args.num_envs, expected_width), 'Wrong expert AMP shape')
    require(wrapper.num_actions == 29, 'Policy action interface changed')
    report['layout'] = dict(robot=str(G1_CONTACT9_CAPTURE_USD_PATH), bodies=48, robot_shapes=49,
                            amp_width=expected_width, num_actions=29, obs_format=wrapper.get_obs_format(),
                            collector=raw.contact9_collector.audit, expert=raw.contact9_expert.metadata)
    report['phase'] = 'transition_checks'
    terminal_step = None
    incomplete_counts = []
    normal_max, friction_max, reconstruction_max = 0, 0, 0.
    resets = 0
    durations = []
    torch.cuda.synchronize()
    for i in range(args.steps):
        # Force one genuine automatic timeout only after its history is complete.
        force_terminal = terminal_step is None and int(raw.contact9_history.count[0]) == 10
        if force_terminal:
            raw.episode_length_buf[0] = raw.max_episode_length - 1
        before = raw.sim.current_time_step_index
        t0 = time.perf_counter()
        # This pre-training diagnostic is followed by runner construction and
        # an ordinary reset. Keep Isaac's lazy caches as ordinary tensors;
        # runner.learn below exercises the real inference-mode rollout path.
        with torch.no_grad():
            obs, rewards, done, info = wrapper.step(torch.zeros(args.num_envs, 29, device=raw.device))
        torch.cuda.synchronize()
        durations.append(time.perf_counter()-t0)
        require(raw.sim.current_time_step_index-before == 4, 'A control transition did not contain exactly four physics steps')
        for name, value in info['observations'].items():
            require(torch.isfinite(value).all().item(), 'Non-finite observation group: '+name)
        capture = info['contact9_capture']
        require(capture['substeps'] == 4 and not capture['health_flags'].any().item(), 'Invalid contact sample')
        if i < 9:
            require(not info['contact9_amp_valid'].any().item(), 'The first nine physical intervals must have incomplete histories')
        require((~info['contact9_amp_valid'] | (capture['history_count'] == 10)).all().item(), 'Incomplete history marked valid')
        require(torch.equal(info['observations']['amp_policy'], info['contact9_amp_policy']), 'Wrapper lost pre-reset AMP')
        normal_max = max(normal_max, int(capture['max_normal_count']))
        friction_max = max(friction_max, int(capture['max_friction_count']))
        reconstruction_max = max(reconstruction_max, float(capture['max_reconstruction_error_N']))
        resets += int(done.sum())
        if force_terminal:
            require(bool(done[0]), 'Forced timeout did not reset environment zero')
            require(bool(info['contact9_amp_valid'][0]), 'Complete terminal history was discarded')
            require(int(raw.contact9_history.count[0]) == 0, 'Reset history was not cleared')
            require(raw._contact9_policy_observation[0].eq(0).all().item(), 'New episode AMP still contains old data')
            require(info['observations']['amp_policy'][0].abs().sum().item() > 0, 'Terminal AMP was replaced by reset padding')
            terminal_step = i
        if terminal_step is not None and 1 <= i-terminal_step <= 9:
            require(not bool(info['contact9_amp_valid'][0]), 'Incomplete post-reset history reached AMP')
            incomplete_counts.append(int(raw.contact9_history.count[0]))
        if i % 32 == 0:
            print(json.dumps(dict(phase='transitions', step=i, resets=resets, valid=int(info['contact9_amp_valid'].sum()))),flush=True)
    require(terminal_step is not None, 'No complete terminal transition was exercised')
    require(len(incomplete_counts) == 9, 'Post-reset incomplete history checks were not completed')
    require(any(count > 0 for count in incomplete_counts), 'Post-reset history did not resume')
    report['transitions'] = dict(passed=True, steps=args.steps, forced_terminal_step=terminal_step,
        post_reset_incomplete_counts=incomplete_counts, resets=resets, normal_patch_max=normal_max,
        friction_patch_max=friction_max, reconstruction_max_error_N=reconstruction_max,
        steady_control_step_seconds=float(np.median(durations[10:])),
        steady_environment_steps_per_second=float(args.num_envs/np.median(durations[10:])))
    report['phase'] = 'optimizer_checks'
    agent = load_cfg_from_registry(args.task, 'instinct_rl_cfg_entry_point')
    agent.device = args.device
    agent.seed = args.seed
    agent.max_iterations = args.learn_iterations
    agent.save_interval = max(1, args.learn_iterations)
    normalizers = getattr(agent,'normalizers',{}) or {}
    require(not ({'amp_policy','amp_reference'} & set(normalizers)), 'Runner normalizer would see invalid AMP padding')
    # Keep the actual resolved configuration beside this real checkpoint so
    # the independent CPU analysis need not infer its feature schema/defaults.
    dump_yaml(str(args.output/'training'/'params'/'env.yaml'), cfg)
    dump_yaml(str(args.output/'training'/'params'/'agent.yaml'), agent)
    runner = OnPolicyRunner(wrapper, agent.to_dict(), log_dir=str(args.output/'training'), device=args.device)
    # Retain the configured reward/regularization factors for audit.
    require(runner.alg.discriminator_reward_coef == .25, 'AMP reward coefficient changed')
    require(runner.alg.discriminator_logit_weight_decay_coef == .04, 'AMP logit coefficient regression')
    initial_policy = {k:v.detach().clone() for k,v in runner.alg.actor_critic.state_dict().items()}
    initial_disc = {k:v.detach().clone() for k,v in runner.alg.discriminator.state_dict().items()}
    original_process = runner.alg.process_env_step
    reward_checks = []
    def checked_process(rewards, dones, infos, next_obs, next_extra_obs):
        index = runner.alg.storage.step
        original_process(rewards,dones,infos,next_obs,next_extra_obs)
        valid = infos['contact9_amp_valid']
        raw_amp = infos['step']['discriminator_reward']
        require(raw_amp[~valid].eq(0).all().item(), 'Incomplete history received an AMP reward')
        expected = rewards + .25*raw_amp*runner.alg.auxiliary_reward_per_env_reward_coefs
        if 'time_outs' in infos:
            expected = expected + runner.alg.gamma*runner.alg.storage.values[index]*infos['time_outs'].unsqueeze(1)
        error=(runner.alg.storage.rewards[index]-expected).abs().max().item()
        require(error<2e-5,'PPO applied an incorrect AMP coefficient or extra timestep factor')
        reward_checks.append(error)
    runner.alg.process_env_step=checked_process
    start=time.perf_counter()
    runner.learn(args.learn_iterations, init_at_random_ep_len=False)
    if runner.writer is not None:
        runner.writer.flush(); runner.writer.close()
    def check_weights(current, initial, label):
        require(all(torch.isfinite(v).all().item() for v in current.values()),label+' contains non-finite weights')
        require(any(not torch.equal(v,initial[k]) for k,v in current.items()),label+' never updated')
    check_weights(runner.alg.actor_critic.state_dict(),initial_policy,'Policy')
    check_weights(runner.alg.discriminator.state_dict(),initial_disc,'Discriminator')
    optimizer_steps={}
    for name, optimizer in (('policy',runner.alg.optimizer),('discriminator',runner.alg.discriminator_optimizer)):
        steps=[]
        for state in optimizer.state.values():
            for key,value in state.items():
                if isinstance(value,torch.Tensor):
                    require(torch.isfinite(value).all().item(),name+' optimizer is non-finite')
                    require(not value.is_inference(),name+' optimizer allocated inference tensors')
                if key=='step':steps.append(float(value))
        require(steps and min(steps)>0,name+' optimizer never stepped')
        optimizer_steps[name]=dict(min=min(steps),max=max(steps),parameters=len(steps))
    report['optimization'] = dict(passed=True, iterations=args.learn_iterations, seconds=time.perf_counter()-start,
        optimizer_steps=optimizer_steps, checkpoints=[str(p) for p in (args.output/'training').glob('model_*.pt')],
        reward_coefficient_checks=len(reward_checks),max_reward_reconstruction_error=max(reward_checks,default=0.),
        amp_reward_coefficient=runner.alg.discriminator_reward_coef,
        logit_weight_decay_coefficient=runner.alg.discriminator_logit_weight_decay_coef)
    report['gpu'] = dict(allocated_GiB=torch.cuda.memory_allocated()/1024**3,
                         peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3)
    report.update(status='passed', phase='complete')
    wrapper.close()


def main():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',default='Instinct-Parkour-Contact9-Amp-G1-v0')
    parser.add_argument('--num_envs',type=int,default=4)
    parser.add_argument('--steps',type=int,default=48)
    parser.add_argument('--learn-iterations',type=int,default=5)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path,required=True)
    AppLauncher.add_app_launcher_args(parser);args=parser.parse_args()
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='failed',phase='startup',task=args.task,num_envs=args.num_envs,
                started=datetime.now().astimezone().isoformat())
    app=None
    try:
        # Use Kit's supported fast shutdown. The explicit result JSON below is
        # authoritative even when Kit terminates Python during native cleanup.
        app=AppLauncher(args,fast_shutdown=True).app
        run(args,report)
    except BaseException as error:
        report.update(error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        report['finished']=datetime.now().astimezone().isoformat()
        def json_scalar(value):
            if hasattr(value,'item'):return value.item()
            if hasattr(value,'tolist'):return value.tolist()
            return str(value)
        (args.output/'report.json').write_text(json.dumps(report,indent=2,default=json_scalar)+'\n')
        print(json.dumps(report,default=json_scalar),flush=True)
        if app is not None:app.close(wait_for_replicator=False)


if __name__=='__main__':main()
