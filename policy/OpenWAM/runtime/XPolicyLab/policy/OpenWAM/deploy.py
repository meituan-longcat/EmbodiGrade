def eval_one_episode(task_env, model_client):
    model_client.call(func_name="reset")
    while not task_env.is_episode_end():
        model_client.call(func_name="update_obs", obs=task_env.get_obs())
        actions = model_client.call(func_name="get_action")
        for action_index, action in enumerate(actions):
            task_env.take_action(action)
            if task_env.is_episode_end() or action_index + 1 == len(actions):
                break
            model_client.call(func_name="update_obs", obs=task_env.get_obs())


def eval_one_episode_batch(task_env, model_client):
    model_client.call(func_name="reset")
    while not task_env.is_episode_end():
        env_indices = task_env.get_running_env_idx_list()
        model_client.call(
            func_name="update_obs_batch",
            obs=task_env.get_obs_batch(env_indices),
        )
        actions = model_client.call(func_name="get_action_batch", obs=env_indices)
        chunk_size = len(actions[0])
        for action_index in range(chunk_size):
            task_env.take_action_batch(
                [env_actions[action_index] for env_actions in actions],
                env_indices,
            )
            if task_env.is_episode_end() or action_index + 1 == chunk_size:
                break
            running = set(task_env.get_running_env_idx_list())
            keep = [
                index for index, env_idx in enumerate(env_indices) if env_idx in running
            ]
            actions = [actions[index] for index in keep]
            env_indices = [env_indices[index] for index in keep]
            model_client.call(
                func_name="update_obs_batch",
                obs=task_env.get_obs_batch(env_indices),
            )
