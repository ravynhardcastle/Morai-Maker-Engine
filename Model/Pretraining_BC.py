"""

Please note:
This code is using pre-training data which is not "public" and thus this code is available, but it refers to .csv and .txt
files which are in hidden folder.
"""

# ————— IMPORTS ————— #
#region Imports
import random
from pathlib import Path
import numpy as np
from tqdm.keras import TqdmCallback
# Personal File Imports
from tile_config import allNames, actions
from Server_BC import server_build_model, MODEL_PATH, server_process_godot_data, server_add_history, map_length, map_height
from Extraction import extract_levels, testNames
from MegaObjects_BC import MegaObjectConfig
#endregion
# ————— END IMPORTS ————— #



# ————— DATA LOADING ————— #
#region Data Loading
def load_placements():
	inputs, targets = [], []
	for file_name, level in extract_levels().items():
		if file_name.stem.split("-")[0] in testNames:
			continue
		for objects, history, (x, y, z) in level["placements"]:
			if allNames[z] not in actions:
				continue # Flag and Mario aren't valid
			objects_list = [{"name": allNames[oz], "coords": (ox, oy)} for ox in objects for oy in objects[ox] for oz in objects[ox][oy]]
			start = random.randint(max(0, x - map_length + 1), min(x, 100 - map_length)) # old levels are always 100 wide
			window = server_add_history(server_process_godot_data(objects_list, start, allNames), history, start)
			inputs.append(window.astype(np.uint8))
			targets.append(((x - start) * map_height + y) * MegaObjectConfig.NUM_ACTIONS + z)
	return np.array(inputs), np.array(targets)
#endregion
# ————— END DATA LOADING ————— #





# ————— PUBLIC API ————— #
def pre_training(force_train: bool = False):

	if MODEL_PATH.exists() and not force_train:
		print("[Pretraining] We already have a model, we are not re-training")
		return

	inputs, targets = load_placements()
	# build the model with the same code as before
	model = server_build_model()
	model.fit(x=inputs,
			  y=targets,
			  epochs=3,
			  batch_size=64,
			  shuffle=True,
			  verbose=0,
			  callbacks=[TqdmCallback(verbose=1)])

	# Server.py loads this same path on startup
	Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
	model.save_weights(MODEL_PATH)
	print(f"Saved {MODEL_PATH}")
# ————— END PUBLIC API ————— #



def main():
	pre_training()


if __name__ == '__main__':
	main()