# ————— IMPORTS ————— #
import copy
import json
import numpy as np
from pathlib import Path

from Extraction import extract_levels
from Server import server_create_model, ServerConfig, ServerState, server_create_socket, server_send, init_server, attempt_server_receive, server_reply, map_length, map_height, server_get_suggestions
import tensorflow as tf
#tf.config.set_visible_devices([], 'GPU')
for gpu in tf.config.list_physical_devices('GPU'):
	tf.config.experimental.set_memory_growth(gpu, True) # Leave some memory for Godot
from rich.progress import track
from sklearn.cluster import DBSCAN
# Personal File Imports
from tile_config import allNames
# ————— END IMPORTS ————— #

# ————— CONSTANTS ————— #
LEVEL_WIDTH = 100
MIN_CLUSTER_SIZE = 4 # How many objects are in one cluster
MAX_GAP = 1 # How many blocks away can blocks be from eachother but still count
SELECTION_MARGIN = 1 # How many cells of context are added around a selection
RECORD_PATH = Path(__file__).resolve().parent / "model_suggestions.jsonl"
# ————— END CONSTANTS ————— #

def to_list(objects: dict[int, dict[int, list[int]]]) -> list[dict]:
	return [{"name": allNames[z], "coords": (x + 1 if allNames[z] == "Flag" else x, y)} for x in objects for y in objects[x] for z in objects[x][y]]

def pick_camera(ai_actions: dict[int, dict[int, list[int]]], previous_camera: int) -> int:
	# Guesses what the camera position should be by checking the most likely spot based on objects placed
	best_camera = previous_camera
	best_count = -1
	for camera in range(0, LEVEL_WIDTH - map_length + 1):
		count = 0
		for x in ai_actions:
			if camera <= x < camera + map_length:
				for y in ai_actions[x]:
					count += len(ai_actions[x][y])
		if count > best_count or (count == best_count and abs(camera - previous_camera) < abs(best_camera - previous_camera)):
			best_camera = camera
			best_count = count
	return best_camera

def main():
	levels = extract_levels() # TODO: specify data path for testing set seperate from training set. For now we're just doing it all

	config = ServerConfig()
	model = server_create_model()
	initial_weights = model.get_weights()
	listener = server_create_socket(config)

	conn, addr = init_server(config, listener)

	# Initialize variables
	server_state = ServerState()

	def server_send_actions(override_actions: dict[int, dict[int, list[int]]], is_ai: bool):
		server_reply(conn, model, server_state, override_actions, is_ai)

	def server_receive() -> bool:
		while True:
			server_turn: bool | None = attempt_server_receive(conn, model, server_state, False)
			if server_turn is None:
				continue
			if server_turn:
				return True
			else:
				print("Server error. Stopping evaluation.")
				return False

		print("Server turn somehow interrupted?")
		return False

	def make_selections(objects: dict[int, dict[int, list[int]]], positive: bool) -> list[dict]:
		# One box per cluster, in the same format Godot sends selections
		selections: list[dict] = []
		if len(objects) == 0: return selections

		# Very similar to making the occupied grids in Godot
		points: list[tuple[int, int]] = []
		owners: list[tuple[int, int, int]] = []
		for x in objects:
			for y in objects[x]:
				for obj in objects[x][y]:
					width, height = server_state.object_sizes.get(allNames[obj], (1, 1))
					left = x + 1 if allNames[obj] == "Flag" else x
					for dx in range(width):
						for dy in range(height):
							points.append((left + dx, y + dy))
							owners.append((left, y, obj))

		if (len(set(owners))) < MIN_CLUSTER_SIZE:
			return selections

		# cluster with a density scan
		labels = DBSCAN(eps=MAX_GAP, min_samples=1, metric="chebyshev").fit_predict(np.array(points))
		cluster_cells: dict[int, set[tuple[int, int]]] = {}
		cluster_owners: dict[int, set[tuple[int, int, int]]] = {}
		for i, label in enumerate(labels):
			if label not in cluster_cells:
				cluster_cells[label] = set()
			cluster_cells[label].add(points[i])
			if label not in cluster_owners:
				cluster_owners[label] = set()
			cluster_owners[label].add(owners[i])

		for label in cluster_cells:
			# Add a margin so that we can see context of the selection, maybe not necessary
			if len(cluster_owners[label]) >= MIN_CLUSTER_SIZE:
				# Only add context to negatives cuz positives let you place on partial things
				margin = 0 if positive else SELECTION_MARGIN
				min_x = max(min(cell[0] for cell in cluster_cells[label]) - margin, 0)
				min_y = max(min(cell[1] for cell in cluster_cells[label]) - margin, 0)
				max_x = min(max(cell[0] for cell in cluster_cells[label]) + margin, LEVEL_WIDTH - 1)
				max_y = min(max(cell[1] for cell in cluster_cells[label]) + margin, map_height - 1)
				selections.append({"position": [min_x, max_y], "size": [max_x - min_x + 1, max_y - min_y + 1], "positive": positive, "guess": True})
		return selections

	records = open(RECORD_PATH, "w", buffering=1)
	print("Evaluations start")
	for level_name in track(levels, description="Evaluating levels..."):
		#if level_name not in testNames: continue # Only evaluate the test set, enable this later
		model.set_weights(initial_weights)
		for variable in model.optimizer.variables:
			variable.assign(tf.zeros_like(variable))
		server_state = ServerState(object_sizes=server_state.object_sizes, object_layers=server_state.object_layers)
		server_send({"clear": True}, conn)

		level = levels[level_name]
		final_level: dict[int, dict[int, list[int]]] = level["final_level"]

		server_send({"end_turn": True}, conn)
		if not server_receive():
			return

		camera = 0
		for turn in range(len(level["player_actions"]) - 1):
			state: dict[int, dict[int, list[int]]] = level["state"][turn]
			additions: int = level["additions"][turn]
			removals: int = level["removals"][turn]
			player_actions: dict[int, dict[int, list[int]]] = level["player_actions"][turn]
			ai_actions: dict[int, dict[int, list[int]]] = level["ai_actions"][turn]
			ai_accepteds: dict[int, dict[int, list[int]]] = level["ai_accepteds"][turn]
			ai_removals: dict[int, dict[int, list[int]]] = level["ai_removals"][turn]
			player_removals: dict[int, dict[int, list[int]]] = level["player_removals"][turn]

			if turn > 0:
				model_suggestions, _ = server_get_suggestions(model, copy.deepcopy(server_state))
				records.write(json.dumps({"level": str(level_name), "turn": turn, "camera": server_state.thisStartX,
										  "model": model_suggestions, "ai": to_list(ai_actions), "ai_accepted": to_list(ai_accepteds), "ai_removed": to_list(ai_removals),
										  "player_added": to_list(player_actions), "player_removed": to_list(player_removals), "final_level": to_list(final_level)}) + "\n")
				server_send_actions(ai_actions, True)
				server_send({"selections": make_selections(ai_removals, False) + make_selections(ai_accepteds, True)}, conn)

			server_send({"remove": to_list(player_removals)}, conn)

			# player action
			server_send_actions(player_actions, False)

			next_ai_actions = level["ai_actions"][turn + 1] if turn + 1 < len(level["ai_actions"]) else {}
			camera = pick_camera(next_ai_actions, camera)
			server_send({"camera": camera}, conn)
			server_send({"end_turn": True}, conn)

			if not server_receive():
				return
	records.close()
	print("Evaluations end")

if __name__ == '__main__':
	main()