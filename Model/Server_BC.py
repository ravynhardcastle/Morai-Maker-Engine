#!/usr/bin/env python
# scp ./testserver.py eilab@morrible.cc.gt.atl.ga.us:./Desktop/UserStudyResults/testserver.py

# ————— IMPORTS ————— #
#region Imports
from dataclasses import dataclass, field
import json
import socket, struct
from pathlib import Path
import numpy as np
import tensorflow as tf
import random
from tensorflow.keras import layers, models, optimizers

#tf.config.set_visible_devices([], 'GPU')
for gpu in tf.config.list_physical_devices('GPU'):
	tf.config.set_logical_device_configuration(gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=16000)])  # Leave some memory for Godot

# Personal File Imports
from MegaObjects_BC import MegaObjectConfig, MegaObject_sync_slots, MegaObject_seed
from tile_config import allNames, actions
#endregion
# ————— END IMPORTS ————— #

MASK_UNDERGROUND_BRICKS = True # Whether to forbid the model from placing the top row of bricks found in underground levels

# ————— CONFIG ————— #
#region Config
# Core Config
@dataclass
class ServerConfig:
	TCP_IP: str = '127.0.0.1' #localhost' (yeah this could stay local host, im just hard coding this for now)
	TCP_PORT: int = 8039
MODEL_PATH = Path(__file__).resolve().parent / "Server_bc.weights.h5"
only_use_seen_tiles = False
map_length = 40  # Left to right
map_height = 15  # Top to bottom
minimumInteractionConfidence = 0.05
maxPicks = 30

@dataclass
class ServerState:
	minimumInteractionConfidence: float = minimumInteractionConfidence
	picks: int = maxPicks
	rejections: set = field(default_factory=set) # HOLD ON TO ALL REJECTIONS. NEVER ADD AGAIN
	
	# ————— Caches ————— #
	object_sizes: dict = field(default_factory=dict) # Initialize the cache
	object_layers: dict = field(default_factory=dict) # Initialize the cache
	seen_tiles: set = field(default_factory=set) # So that the AI won't suggest any block the user hasn't placed yet (i.e. snow background on non-snow levels)
	selection_cache: list = field(default_factory=list)
	MegaObjects_slots: list = field(default_factory=lambda: [None] * MegaObjectConfig.NUM_SLOTS)

	# Reset every turn, passed through the entire pipeline so that evaluation can keep them updated
	fg_grid: list = field(default_factory=list)
	bg_grid: list = field(default_factory=list)
	actionMask: np.ndarray | None = None
	world: set | None = None
	negatives: list | None = None
	currMap: np.ndarray | None = None
	thisStartX: int = -1
	
	# Context
	history: list = field(default_factory=list) # the users last 10 placements as a tuple of (x, y)
	session: list = field(default_factory=list) # (window, target) tuple for every placement this session, for context
	last_suggestions: list = field(default_factory=list) # (window, target, world key), for comparing to find user deletions
#endregion
# ————— END CONFIG ————— #

# ————— Networking Functions ————— #
# region Networking Functions
# Used to receive information from the Godot client.
def server_receive(_bytes, conn):  # This is for the 4 bytes that tell us how many bytes we're about to receive
	buffer = b""
	while len(buffer) < _bytes:
		data = conn.recv(_bytes - len(buffer))
		# adding a check to make sure we dont et stuck if the client disconnects
		if not data:
			raise ConnectionError("Connection closed by the client.")
		buffer += data
	return buffer
# Used to send information to the Godot client.
def server_send(data: dict, connection):
	"""
	This is setup to send some dict of data to the client, referencing Godot code
	"""
	print(f"[Server] Sending data to Godot: {data}")
	print("[Server] ——————————————————————————————")
	json_str = json.dumps(data)
	_bytes = json_str.encode('utf-8')
	prefix = struct.pack(">I", len(_bytes))
	connection.sendall(prefix + _bytes)
# endregion
# ————— END Networking Functions ————— #


# ————— New Implementation ————— #
#region Selections
class Selection_Object:
	"""
	Class that holds the selection information
	"""
	def __init__(self, size, objects, root_position=None):
		self.name = ""# This is whatever "name" this selection (tile) will be called
		self.strength = 0 # this is how much the user likes this selection. high is good, low is bad
		self.size = tuple(size) # (x,y)
		self.objects = objects # the list of "objects" or "actions" that when done will create the selection
		self.root_position = tuple(root_position) if root_position is not None else None # the position of the BOTTOM LEFT CORNER of the selection, with (x,y) also from the bottom left

	def __eq__(self, other: object):
		if not isinstance(other, Selection_Object):
			return False
		return self.size == other.size and self.objects == other.objects

	def __hash__(self):
		return hash((self.size, tuple((o["name"], o["layer"], tuple(o["coords"])) for o in self.objects)))

	def __repr__(self):
		return f"Selection({self.name}, size={self.size}, strength={self.strength}, root={self.root_position}) (bottom left corner)"
	def get_object_actions(self, origin_x, origin_y):
		'''
		if given a starting point, this will provide all the "objects" or "actions" that will rebuild the selection
		'''
		object_actions = []
		for obj in self.objects:
			# construct an "object" in the same syntax the RL agent will expect
			object_actions.append({"coords": (origin_x + obj["coords"][0], origin_y + obj["coords"][1]),"layer": obj["layer"],"name": obj["name"]})
		return object_actions

def server_add_selection(selection_cache, selection, sign):
	# Check to see if this selection is already present within our cache
	for select in selection_cache:
		if select == selection:
			#TODO we may also wanna consider resetting the strength if the sign flips
			# so if its a negative selection and we set it positive, we now treat it as positive
			select.strength += sign
			return

	selection.strength = sign
	selection_cache.append(selection)
def server_process_godot_selection(selection_data, selection_cache, objects_data, fg_data, bg_data):
	"""
	selection_data is a list of dicts in the format:
	List<{'position': [x, y], # THE TOP LEFT OF THE SELECTION, BUT THE GIVEN POSITION IS RELATIVE TO 0,0 BEING THE BOTTOM LEFT CORNER
	      'positive': bool,
	       'size': [width, height]}

	Each selection is turned into a Selection_Object and saved in selection_cache
	"""
	# if we ever just don't send selection data, we will return the old selection_cache
	if not selection_data:
		return selection_cache

	for selection_info in selection_data:
		# obtain the selection and process it into the custom class
		selection, sign = obtain_selection(selection_info)
		# When guessing (from eval) we check to see if the negative selection is actually in the player's data
		# And then don't do that cuz why would they say no to something they like
		if selection_info.get("guess") and sign < 0 and appears_in(selection, objects_data, fg_data, bg_data):
			continue
		server_add_selection(selection_cache, selection, sign)
	return selection_cache
def obtain_selection(selection_info):
	"""
	Builds a Selection_Object from what Godot recorded inside the selection when it was made

	root position of the selection is the BOTTOM LEFT CORNER, RELATIVE TO 0,0 BEING THE BOTTOM LEFT CORNER
	# (this is how other objects are stored in our data set)
	"""

	# Store all our variables
	sel_x, sel_y = selection_info["position"]
	width, height = selection_info["size"]
	sign = 1 if selection_info["positive"] else -1

	# The root is the bottom left cell (sel_y is the top row, so go down height - 1)
	root_x = sel_x
	root_y = sel_y - height + 1

	objects = []
	for obj in selection_info["objects"]:
		objects.append({"coords": (obj["coords"][0] - root_x, obj["coords"][1] - root_y),
						"layer": obj["layer"],
						"name": obj["name"]})
	# EMPTY gets added at the end
	for x, y in selection_info["empty"]:
		objects.append({"coords": (x - root_x, y - root_y), "layer": "fg", "name": "EMPTY"})
	objects.sort(key=lambda o: (o["coords"][1], o["coords"][0], str(o["layer"]).lower(), o["name"]))
	return Selection_Object((width, height), objects, (root_x, root_y)), sign
# —— Negative Selections —— #
def appears_in(selection, objects_data, fg_data, bg_data):
	# Check if the thing we're looking for already exists somewhere
	world = {(obj["name"], obj["layer"].lower(), obj["coords"][0], obj["coords"][1]) for obj in objects_data if obj.get("name") and "layer" in obj and "coords" in obj}
	return any(would_complete_negative(name, layer, x, y, world, [selection], fg_data, bg_data) for name, layer, x, y in world)
### NEGATIVE SELECTIONS
def would_complete_negative(name, layer, x, y_bottom, world, negatives, fg_grid, bg_grid):
	"""
	True if placing a tile with name "name" would complete any negative selection,
	if so, we wanna stop that action from happening

	NOTE, WE ARE REFERENCE FROM THE BOTTOM
	"""
	layer = layer.lower()
	grid_height = len(fg_grid[0])

	def is_empty(px, py):
		gy = (grid_height - 1) - py
		return 0 <= px < len(fg_grid) and 0 <= gy < grid_height and fg_grid[px][gy] == -1 and bg_grid[px][gy] == -1

	for sel in negatives:
		pieces = [(o["name"], o["layer"].lower(), o["coords"][0], o["coords"][1]) for o in sel.objects]
		for (pname, player, dx, dy) in pieces:
			if pname != name or player != layer:
				continue
			# if this placement is that piece, the selection's bottom left would be here
			ox, oy = x - dx, y_bottom - dy
			if all(is_empty(ox + px, oy + py) if n == "EMPTY" else (n, l, ox + px, oy + py) in world
				   for (n, l, px, py) in pieces
				   if not (n == name and l == layer and px == dx and py == dy)):
				return True
	return False
# endregion

# region Data processing
def server_process_godot_data(objects_data, start_x, allNames, map_width:int=40, map_height:int=15):
	"""
	objects_data: list of dicts, each dict has keys "coords", "layer", and "name"
	start_x: the x coord which will be used to offset the x values of the objects in objects_data
	allNames: List of all of the names of objects that can be in the level.

	Godot is indexed from top left
	But we do our personal logic bottom left to be consistent with old morai logs
	"""
	# Create the tensor of our data.
	map = np.zeros((map_width, map_height, len(allNames)), dtype=np.float32)
	# process the objects by connecting them to objects within the allNames list
	for object in objects_data:
		# Deleted objects are empty, and this name SHOULD be in this list
		if object.get("name") not in allNames:
			continue
		x = object["coords"][0] - start_x
		y = object["coords"][1]
		if 0 <= x < map_width and 0 <= y < map_height:
			map[x][y][allNames.index(object["name"])] = 1.0
	return map
def server_process_godot_cache(cache_data):
	"""
	The cache that is sent on the very first send of data, we will cache for use throughout the rest of the application

	ALSO TOP LEFT INDEX ORIGIN
	"""

	# For now its just object sizes (since some stuff like pipes are 2x2)
	object_sizes = {}
	for name in cache_data:
		size = cache_data[name] # this is a string in format "(width,height)"
		size = size.strip("()").split(",")
		object_sizes[name] = (int(size[0]), int(size[1]))
	return object_sizes
def server_add_history(window, history, start_x):
	# This is a layer that is basically a 1 or 0 if it's a recent user placement on top of the map
	recent = np.zeros((map_length, map_height, 1), dtype=np.float32)
	for x, y in history:
		if 0 <= x - start_x < map_length:
			recent[x - start_x][y][0] = 1

	return np.concatenate([window, recent], axis=2)
def server_unlearn(model, windows, targets):
	# Lower the odds of selections users delete, 'unlearning' them
	with tf.GradientTape() as tape:
		scores = model(np.array(windows), training=True)
		p = tf.gather(tf.nn.softmax(scores), np.array(targets), batch_dims=1)
		loss = -tf.reduce_mean(tf.math.log(1 - p + 1e-7))
	grads = tape.gradient(loss, model.trainable_variables)
	model.optimizer.apply_gradients(zip(grads, model.trainable_variables))
# endregion

# region Action Masking and Tile Placement
def server_check_tile_placement(tile, pos, occupied_grid, object_sizes):
	# pretty much the copy from the Godot implementation + adding a bounds check
	# Get the size of the tile we are trying to check
	selected_size = object_sizes[tile]
	fill_grid = []
	for x in range(selected_size[0]):
		for y in range(selected_size[1]):
			fill_grid.append((pos[0] + x, pos[1] - y))
			# Out of bounds check to make sure the placement doesnt go.. well.. out of bounds
			if pos[0] + x < 0 or pos[0] + x >= len(occupied_grid) or pos[1] - y < 0 or pos[1] - y >= len(occupied_grid[pos[0] + x]):
				return None
			# if we hit anything other than a "-1", then we know this is trying to place overtop of another object
			if occupied_grid[pos[0] + x][pos[1] - y] != -1:
				return None

	# if we successfully return this, we have a List<(x,y)> of all the positions that this tile would occupy
	return fill_grid
def server_fill_placement(fill_grid, occupied_grid):
	for cell in fill_grid:
		occupied_grid[cell[0]][cell[1]] = 0  # just not -1, to show SOMETHING is here
def server_get_action_mask(fg_grid, bg_grid, object_sizes, object_layers, seen_tiles, start_x, actions, map_width: int = 40, map_height: int = 15, MegaObject_slots=None, world=None):
	mask = np.zeros((map_width, map_height, MegaObjectConfig.NUM_ACTIONS), dtype=bool)
	for x in range(map_width):
		for y in range(map_height):
			for z in range(len(actions)):
				tile = actions[z]
				if tile not in object_sizes or tile not in object_layers or (only_use_seen_tiles and tile not in seen_tiles):
					continue
				fg = object_layers[tile] == "fg"
				occupied_grid = fg_grid if fg else bg_grid
				# flip because our model is bottom up but the grids are top down
				mask[x][y][z] = server_check_tile_placement(tile, (x + start_x, (map_height - 1) - y), occupied_grid,object_sizes) is not None

	# ————— Handle MegaObjects ————— #
	if MegaObject_slots is not None:
		# Go through all our MegaObject_slots, and ensure we can actually place it
		for s, sel in enumerate(MegaObject_slots):
			# make sure its not an empty slot
			if sel is None:
				continue
			# Checks a mask for the mega object (to see if we can place it).
			for x in range(map_width):
				for y in range(map_height):
					mask[x][y][MegaObjectConfig.SLOT_START + s] = server_check_megaobject_placement(sel, (x + start_x, y), fg_grid, bg_grid, object_sizes, seen_tiles, world) is not None
	# Don't suggest the underground brick ceiling unless the user has put bricks in that row themselves
	if MASK_UNDERGROUND_BRICKS:
		ceiling_y = map_height - 2 # Second from the top is how it gets placed in underground levels
		user_made_ceiling = world is not None and any(name == "Block" and y == ceiling_y for name, layer, x, y in world)
		if not user_made_ceiling:
			mask[:, ceiling_y, actions.index("Block")] = False
	return mask
	
	return mask
# endregion

# region Mega Tile Slots
def server_check_megaobject_placement(sel, root, fg_grid, bg_grid, object_sizes, seen_tiles, world=None):
	"""
	Looks so see if we can place a MegaObject at a specific root location
	This loops through all of the objects in the Object and ensure that we are able to place them into the world.
	"""
	fills = []
	# Search through all of the objects within the MegaObject
	for o in sel.objects:
		# Store the name
		name = o["name"]
		# We can skip these, since this is just a place holder for empty space
		if name == "EMPTY":
			continue
		layer = o["layer"].lower()
		abs_x = root[0] + o["coords"][0]
		abs_y = root[1] + o["coords"][1]
		# See if its already placed on the map
		if world is not None and (name, layer, abs_x, abs_y) in world:
			continue
		# make sure its a valid tile
		if name not in object_sizes or (only_use_seen_tiles and name not in seen_tiles):
			return None
		# Pick the grid
		grid = fg_grid if layer == "fg" else bg_grid
		# grids are top down, our coordinates are bottom up
		pos = (abs_x, (map_height - 1) - abs_y)
		fill = server_check_tile_placement(name, pos, grid, object_sizes)
		if fill is None:
			return None
		fills.append((fill, grid))
	return fills if fills else None
# ————— END New Implementation ————— #


# region Model Creation & Server Setup
def server_build_model(learning_rate=0.001, conv_filters=(96,) * 8, kernel_sizes=(3,) * 8, dilations=(1, 1, 2, 2, 4, 4, 8, 8), n_actions=MegaObjectConfig.NUM_ACTIONS):
	network_inputs = layers.Input(shape=(map_length, map_height, len(allNames) + 1))
	conv = network_inputs
	for filters, kernel, dilation in zip(conv_filters, kernel_sizes, dilations):
		conv = layers.Conv2D(filters=filters, kernel_size=kernel, dilation_rate = dilation, padding='same', activation='relu')(conv)
	network_output = layers.Flatten()(layers.Conv2D(n_actions, 1)(conv)) # flattend but basically just 1 score per cell/tile
	model = models.Model(inputs=network_inputs, outputs=network_output)
	model.compile(
		optimizer=optimizers.Adam(learning_rate=learning_rate),
		loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
		metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")]
	)
	return model

def server_create_model(force_retrain: bool = False):
	if force_retrain:
		print("[Server] Force retrain is set to true. if this is an accident change it in main()")
	model = server_build_model()
	# Adam's state from pretraining
	model.optimizer.build(model.trainable_variables)
	try:
		# try to load the model if we have one
		if MODEL_PATH.exists() and (not force_retrain):
			print("[Server] We have a pretrained model, loading it.")
			model.load_weights(str(MODEL_PATH))
		else:
			print("[Server] No pretrained model found, training a new one.")
			from Pretraining_BC import pre_training
			pre_training(True) # bool for if we want to force a retrain
			model.load_weights(str(MODEL_PATH))

		print("Model weights loaded")
	except Exception as e:
		print("model weights no failed to load: " + str(e))
	model.optimizer.learning_rate.assign(0.0001)
	return model
def server_create_socket(config: ServerConfig):
	TCP_IP = config.TCP_IP
	TCP_PORT = config.TCP_PORT

	s = socket.socket()
	s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) # reuse existing addresses
	s.bind((TCP_IP, TCP_PORT))
	s.listen(1)
	return s
# endregion
def init_server(config: ServerConfig, listener):
	print("————— Starting Server Connection —————")

	# Wait for the server connection
	print(f"[Server] Listening on {config.TCP_IP}:{config.TCP_PORT}")
	print(f"[Server] Waiting for connection from Godot.")
	conn, addr = listener.accept()
	print(f"[Server] Connected {addr}. Thanks Godot! :)")

	return conn, addr


def server_connection_handler(config: ServerConfig, listener, model):
	conn, addr = init_server(config, listener)

	state = ServerState()
	# WAIT FOR PROMPT

	while 1:
		if attempt_server_receive(conn, model, state) == False:
			break

def attempt_server_receive(conn, model, state: ServerState, reply: bool = True) -> bool | None:
	try:
		length = struct.unpack(">I", server_receive(4, conn))[0]  # 4 because that's how many bytes we set in godot
		data = json.loads(server_receive(length, conn))
		print(f"Successfully obtained data from Godot! Payload size: {length} bytes")

		# FOR TESTING -----------------------
		# we will send a message back to Godot to inform them we recieved their data
		data_payload = {'msg': "[Server-msg] Data received successfully!"}
		server_send(data_payload, conn)
		# ------------------------------------
		if len(data) > 0:
			# Data that's to be received comes in a dictionary in the following format:
			# Other notes to remember [0,0] is the top left corner of the grid
			'''
			{'bg': [[]], # where this contains a values of either -1 (nothing) or the index of whatever object is in this location, within the 'allNames" list (I assume)
			'fg': [[]], # same as above, but for foreground objects,
			'objects': [{'coords': [x, y],
						 'layer': 'BG' or 'FG',
						 'name': str, # name of the object, which should be in the allNames list
			'camera': int, the x value of the camera, used for its offset.
			'''
			# ————— Extract Data & Prepare Variables ————— #
			bg_data = data["bg"]
			fg_data = data["fg"]
			objects_data = data["objects"]
			# Fill the object_layers "cache" (its not really a cache I know)
			for object in objects_data:
				if "name" in object and "layer" in object:
					state.object_layers[object["name"]] = object["layer"].lower() # its capitals in Godot
					state.seen_tiles.add(object["name"])
			state.thisStartX = int(data["camera"]) # jk this is actually called "camera"
			if "cache" in data:
				state.object_sizes = server_process_godot_cache(data["cache"])
			if "fg_objects" in data:
				for name in state.object_sizes:
					state.object_layers[name] = "fg" if name in data["fg_objects"] else "bg"
			strength_before = {id(s): s.strength for s in state.selection_cache}
			# record which selections got added / updated
			touched_selections = []
			if "selections" in data:
				state.selection_cache = server_process_godot_selection(data["selections"], state.selection_cache,objects_data, fg_data, bg_data)
				touched_selections = [s for s in state.selection_cache if s.strength > 0 and s.strength > strength_before.get(id(s), 0)]
			if len(state.selection_cache) > 0:
				print("----- Printing Selection Cache -----")
				print(state.selection_cache)
				print("------------------------------------")
			# ————— Need to convert everything to tensors ————— #
			state.currMap = server_process_godot_data(objects_data, state.thisStartX, allNames, map_length, map_height)
			# ————— Action Masking ————— #
			# making a copy, since these get modified and I dont wanna mess up the main ones
			state.fg_grid = [column[:] for column in fg_data]
			state.bg_grid = [column[:] for column in bg_data]
			state.negatives = [s for s in state.selection_cache if s.strength < 0]
			state.world = {(o["name"], o["layer"].lower(), o["coords"][0], o["coords"][1])for o in objects_data if o.get("name") and "layer" in o and "coords" in o}
			# ————— Retrain ————— #
			session_before = len(state.session)
			# learn only from placements that are actually present
			present = {(o["name"], o["coords"][0], o["coords"][1]) for o in objects_data if o.get("name") and "coords" in o}
			for k, action in enumerate(data["actions"]):
				if action["name"] not in actions:
					continue # never place mario or flag
				if (action["name"], action["coords"][0], action["coords"][1]) not in present:
					continue # placed but user didnt keep it
				x, y = action["coords"]
				z = actions.index(action["name"])
				# context before this placement
				later = [(a["name"], a["coords"]) for a in data["actions"][k:]]
				before = [o for o in objects_data if (o.get("name"), o.get("coords")) not in later]
				# window is random here so that the model doesn't generalize to the center
				start = random.randint(max(0, x - map_length + 1), min(x, len(fg_data) - map_length))
				window = server_add_history(server_process_godot_data(before, start, allNames), state.history, start)
				state.session.append((window, ((x - start) * map_height + y) * MegaObjectConfig.NUM_ACTIONS + z))
				state.history = (state.history + [(x, y)])[-10:]
			# also ai suggestions the user liked are good too
			accepted = [s for s in state.last_suggestions if s[2] in state.world]
			state.session.extend((s[0], s[1]) for s in accepted)
			if len(state.session) > session_before:
				# Guarantee the most recent turn is in there to followup then grab 256 random previous placements
				batch = state.session[session_before:] + random.sample(state.session[:session_before], min(256, session_before))
				print("RETRAIN")
				model.fit(np.array([b[0] for b in batch]), np.array([b[1] for b in batch]), epochs=3, batch_size=32, verbose=0)
			# Unlearn deletions
			deleted = [s for s in state.last_suggestions if s[2] not in state.world] # If thing in last suggestions doesn't exist anymore
			if deleted:
				print("UNLEARN " + str(len(deleted)))
				server_unlearn(model, [s[0] for s in deleted], [s[1] for s in deleted])

			# ————————————————————————————————————
			# Setup Mega Objects
			MegaObject_sync_slots(state, model)
			for sel in touched_selections:
				MegaObject_seed(model, state, sel)
			state.actionMask = server_get_action_mask(state.fg_grid, state.bg_grid, state.object_sizes, state.object_layers, state.seen_tiles, state.thisStartX, actions, map_length, map_height, MegaObject_slots=state.MegaObjects_slots, world=state.world)

			# REPLY
			if reply:
				server_reply(conn, model, state)

			return True
	except ConnectionError as e:
		print(f"[Server] Connection error: {e}. Closing Connection")
		conn.close()
		del conn
		return False
	except KeyboardInterrupt:
		conn.close()
		del conn
		return False

	return None


def server_reply(conn, model, state: ServerState, override_actions: dict[int, dict[int, list[int]]] | None = None,
				is_ai: bool = True):
	assert state.currMap is not None and state.actionMask is not None and state.world is not None
	if override_actions is not None:
		server_suggestions = []
		for x in override_actions:
			for y in override_actions[x]:
				for z in override_actions[x][y]:
					godot_x = x + 1 if allNames[z] == "Flag" else x  # Godot has the flag on the right of what they have it in Unity
					server_suggestions.append(
						{"coords": (godot_x, y), "name": allNames[z], "size": state.object_sizes.get(allNames[z]),
						 "confidence": 1.0})
					if is_ai and z < MegaObjectConfig.PLACEHOLDER_INDEX:
						state.rejections.add((actions[z], x, y))
		server_send({"suggestions": server_suggestions}, conn)
		return

	# Yippie, time to send to Godot!
	server_send({"suggestions": server_get_suggestions(model, state)}, conn)

def server_get_suggestions(model, state: ServerState):
	"""
	Everything the model wants to suggest right now. Changes state (rejections, world, grids) like a real reply would,
	so pass in a copy of the state to just look without changing anything
	"""
	currMap = state.currMap.copy()
	allowed = state.actionMask.copy()
	sents = []
	# Look for mega objects first
	MegaObjects_suggestions = []
	state.last_suggestions = []
	picks = 0
	
	while picks < state.picks and allowed.any():
		window = server_add_history(currMap, state.history, state.thisStartX)
		scores = model(np.array([window]), training=False).numpy()[0].reshape(map_length, map_height, MegaObjectConfig.NUM_ACTIONS)
		scores[~allowed] = -np.inf # action mask
		x, y, z = map(int, np.unravel_index(np.argmax(scores), scores.shape))
		probs = np.exp(scores - scores.max()) # disallowed spots become 0
		probs /= probs.sum()
		confidence = float(probs[x, y, z])
		if confidence < state.minimumInteractionConfidence and picks > 0:
			break # nothing else it's reasonably sure about
		allowed[x][y][z] = False # Only wanna check them once
		abs_x = x + state.thisStartX
		
		if z >= MegaObjectConfig.SLOT_START:
			s = z - MegaObjectConfig.SLOT_START
			if (MegaObjectConfig.slot_name(s), abs_x, y) in state.rejections:
				continue
			fills = server_check_megaobject_placement(state.MegaObjects_slots[s], (abs_x, y), state.fg_grid, state.bg_grid, state.object_sizes, state.seen_tiles, state.world)
			if fills is None:
				continue
			for fill, grid in fills:
				server_fill_placement(fill, grid)
			state.rejections.add((MegaObjectConfig.slot_name(s), abs_x, y))
			print("SENDING MEGA OBJECT: " + str([MegaObjectConfig.slot_name(s), abs_x, y, confidence]))
			for o in state.MegaObjects_slots[s].get_object_actions(abs_x, y):
				if o["name"] == "EMPTY" or (o["name"], o["layer"].lower(), o["coords"][0], o["coords"][1]) in state.world:
					continue
				state.world.add((o["name"], o["layer"].lower(), o["coords"][0], o["coords"][1]))
				MegaObjects_suggestions.append({"coords": o["coords"], "name": o["name"], "size": state.object_sizes.get(o["name"]), "confidence": confidence})
				if 0 <= o["coords"][0] - state.thisStartX < map_length:
					currMap[o["coords"][0] - state.thisStartX][o["coords"][1]][allNames.index(o["name"])] = 1
		# Now for normal actions
		else:
			if (actions[z], abs_x, y) in state.rejections:
				continue
			layer = state.object_layers[actions[z]]

			# ACTION MASKING, MAKE SURE WE NOTE THAT WE ARE CLAIMING SPACE
			# We try to claim the space (if we can)
			placed_grid = state.fg_grid if layer == "fg" else state.bg_grid
			fill_grid = server_check_tile_placement(actions[z], (abs_x, (map_height - 1) - y), placed_grid, state.object_sizes)
			# nah, cant do it
			if fill_grid is None:
				continue
			if state.negatives and would_complete_negative(actions[z], layer, abs_x, y, state.world, state.negatives, state.fg_grid, state.bg_grid):
				continue # this would finish a negative shape, skip it
			state.world.add((actions[z], layer.lower(), abs_x, y)) # later suggestions in this batch see it
			# fill our local grid so we dont try to place ontop of it later
			server_fill_placement(fill_grid, placed_grid)
			# END ACTION MASKING INCLUSION ————————————————————————————————
			state.rejections.add((actions[z], abs_x, y))
			state.last_suggestions.append((window, (x * map_height + y) * MegaObjectConfig.NUM_ACTIONS + z, (actions[z], layer.lower(), abs_x, y)))
			sents.append([x, y, z, confidence])
			print("SENDING: " + str([actions[z], abs_x, y, confidence]))
			currMap[x][y][z] = 1
			
		picks += 1

	# Slight change in format, all suggestions are gonna be sent at the very end!
	# the format being chosen is:
	'''
	"coords" : (int, int), (x,y), the coordinates of the suggestion
	"name" : str, the name of the suggestion (from allNames / cache. w/e we end up sticking with)
	"size" : (int, int), (width, height), the size of the tile from the cache... we prolly dont need to send this but yeah
	"confidence" : float, the confidence of the suggestion, from the model
	'''
	server_suggestions = []
	for sent in sents:
		server_suggestions.append({
			"coords": (sent[0] + state.thisStartX, sent[1]),
			"name": actions[sent[2]],
			"size": state.object_sizes.get(actions[sent[2]]),  # default size is 1x1 if not found in cache
			"confidence": sent[3]
		})
	server_suggestions.extend(MegaObjects_suggestions)
	return server_suggestions

def main():
	tf.config.set_visible_devices([], 'GPU') # For some reason running the server is faster on CPU even though pretraining is way faster on GPU
	config = ServerConfig()
	listener = server_create_socket(config)
	model = server_create_model()
	server_connection_handler(config=config, listener=listener, model=model)


if __name__ == "__main__":
	main()