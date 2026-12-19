class ModelTemplate:
    """Base template for a policy or model.

    Override these methods to build or load a model, receive observations
    from the environment, generate actions, and reset state between episodes.
    The `self.model` attribute can hold a neural network, a planner, or any
    other policy object.
    """

    RED = "\033[31m"
    RESET = "\033[0m"

    def __init__(self):
        """Initialize the template with no model loaded."""
        self.model = None

    def _error_msg(self, msg: str) -> str:
        return f"{self.RED}[ERROR] {msg}{self.RESET}"

    def update_obs(self, obs):
        """Update the model's current observation.

        The policy server decodes camera colors before calling this, so
        obs["vision"][<camera>]["color"] is always an image array.
        """
        raise NotImplementedError(
            self._error_msg("update_obs() must be implemented by the user.")
        )

    def update_obs_batch(self, obs_list):
        """Update a batch of observations with images decoded as in update_obs()."""
        raise NotImplementedError(
            self._error_msg("update_obs_batch() must be implemented by the user.")
        )

    def get_action(self):
        """Generate an action from the current observation or internal state."""
        raise NotImplementedError(
            self._error_msg("get_action() must be implemented by the user.")
        )

    def get_action_batch(self, env_idx_list=None):
        """Generate a batch of actions from current observations or internal state."""
        raise NotImplementedError(
            self._error_msg("get_action_batch() must be implemented by the user.")
        )

    def reset(self):
        """Reset the model's internal state at the start of a new episode."""
        pass

    def prepare_case(self, case_meta=None):
        """Optional hook called before an action case starts."""
        pass

    def on_trial_end(self, result=None):
        """Optional hook called after a trial finishes."""
        pass
