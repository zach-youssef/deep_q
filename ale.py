from ale_py.vector_env import AtariVectorEnv
import gymnasium as gym

# Helper file for loading gymnasium environment vectors

def load_envs(rom_name, count = 1):
    # This convinence API loads multiple parallel instaces of the same game,
    # applying the same preprocessing and extra configuration options used in literature
    return AtariVectorEnv (
        game = rom_name,
        num_envs = count,

        # These are configured to match the literature and affect preprocesing
        frameskip = 4, # Number of frames an action is repeated before observing again
        grayscale = True,
        stack_num = 4, # Number of consecutive frames observed at a state
        img_height = 84, # Image height post preprocessing
        img_width = 84, # Image width post preprocessing
        maxpool = True, # TODO confirm value
        reward_clipping = True, # TODO confirm value

        # These are configured to match the literature and affect environment behavior
        noop_max = 30, # Param for controling start position variations
        use_fire_reset = True, # For games that require an action to start properly, automatically do this
        episodic_life = False, # TODO check this value (ends episode on death if true)
        life_loss_info = False, # Sends termination like above without resetting env
        max_num_frames_per_episode = 108000, # TODO confirm value, looks equivalent to "30 minutes" of play
        repeat_action_probability = 0.0, # Used to enable "sticky" controller behavior
        full_action_space = False, # Includes actions that do nothing in the action space
        continuous = False,
        continuous_action_threshold = 0.5,

        # Performance controls
        batch_size = 0, # 0 => default / num_envs
        autoreset_mode = gym.vector.AutoresetMode.NEXT_STEP, # The observation one step after termination will be the start of the next game
        num_threads = 0, # 0 => auto
        thread_affinity_offset = -1 # -1 disables afinity
    )

def load_env_names(list_file="./game_list.txt"):
    # Loads a list of all the games used for comparison in literature
    game_list = []
    with open(list_file, 'r') as file:
        for game in file.readlines():
            game_list.append(game.strip())
    return game_list
