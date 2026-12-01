'''
Gameplan notes for this:
This setup uses ONLY positive selections (as negative selections are treated like an action mask)
Positive Selections are going to be treated like a "Mega tile" which will place all its corresponding actions.
To allow the model to support this, we are gonna pre-allocate space in the output for where these tiles can be placed as they
get learnt. this means the model will be limited to only be able to learn N options.
Untill an option ends up claiming one of these spaces, we will simply refer to them as a "NOTHING" slot, to ensure our
output always stays the same. they are all appended to the end of whatever the current actions_list is lookin like

Also something important to consider, is all of these tiles are not present AT ALL in the training data, which means that
we need to "force" the model to consider them, my artificially increasing the confidence of selection a selection when
one is added. (and thus, also reset it if we ever need to)

We need to make sure we are correctly updating and adding to our list whenever we get a new selection

We also need to train the model, so to do that we are gonna "remove" the mega option from the world, and then from that state,
 run a few epochs with that action, and pass in a fake hard coded score for it to look desierable to the model.
 that way the model has the ability to learn off some of it.
'''
# ————— IMPORTS ————— #
# General Imports
from dataclasses import dataclass, field
from tensorflow.keras import layers, models, optimizers
import numpy as np
# Personal File Imports
from tile_config import allNames, actions
# ————— END IMPORTS ————— #

# ————— CONFIG ————— #
#region Config
@dataclass
class MegaObjectConfig:
	NUM_SLOTS = 16  # How many "mega tiles" can this model learn
	PLACEHOLDER_INDEX = actions.index("PLACEHOLDER")  # the action that will act as the start of our placeholders
	NOTHING_INDEX = actions.index("Nothing")  # the "do nothing / empty air" action.
	SLOT_START = len(actions)  # how many actions is there
	MAX_SELECTIONS = 3  # in case we want to limit how many options our agent is allowed to pick per turn
	NUM_ACTIONS = SLOT_START + NUM_SLOTS  # the number of outputs in the model
	SEED_TARGET = 0.50  # what base value this is given when it is added, otherwise its confidence will always be WAY to low
	# Gets the name of this selected_slot in the actions
	@staticmethod
	def slot_name(s):
		return f"SEL_{s}"
#endregion
# ————— END CONFIG ————— #

# ————— MEGA OBJECT FUNCTIONS ————— #
#region Mega Objects
def MegaObject_reset_slot_weights(model, slot, map_length=40, map_height=15):
	'''
	Re-initializes the weights for a specific action slot
	'''
	#Grab the final Dense layer
	dense = [l for l in model.layers if isinstance(l, layers.Dense)][-1]
	k, b = dense.get_weights()

	# Reshape to isolate the spatial dimensions and actions
	in_features = k.shape[0]
	k = k.reshape(in_features, map_length, map_height, MegaObjectConfig.NUM_ACTIONS)
	b = b.reshape(map_length, map_height, MegaObjectConfig.NUM_ACTIONS)
	target_idx = MegaObjectConfig.SLOT_START + slot

	# Re-initialize kernel weights
	limit = np.sqrt(6.0 / (in_features + k.shape[-1]))
	k[..., target_idx] = np.random.uniform(-limit, limit, size=(in_features, map_length, map_height))

	# Reset biases to zero
	b[..., target_idx] = 0.0

	# Reshape back and apply to the layer
	dense.set_weights([k.reshape(in_features, -1), b.reshape(-1)])
def MegaObject_sync_slots(state, model):
	'''
	Updates the avaliable slots
	'''
	# Get the IDs of all of the slots that current posses something (i.e. not None)
	assigned = {id(s) for s in state.MegaObjects_slots if s is not None}
	# loop through all the cache
	for sel in state.selection_cache:
		# if its already been assigned, or its negative, we skip it
		if sel.strength <= 0 or id(sel) in assigned:
			continue
		# find the next index in our list that is avaiable (or "None")
		free = next((i for i, s in enumerate(state.MegaObjects_slots) if s is None), None)
		# if we find none, yikes. erm, just get outta here
		if free is None:
			break

		# Update and assign everything!
		state.MegaObjects_slots[free] = sel
		MegaObject_reset_slot_weights(model, free)
		assigned.add(id(sel))
def MegaObject_get_presence(MegaObjects_slots, world, start_x, map_length=40, map_height=15):

	# Output grid: 1.0 where slot s's mega tile is completely built on the map, 0.0 otherwise
	pres = np.zeros((map_length, map_height, MegaObjectConfig.NUM_SLOTS), dtype=np.float32)

	for s, sel in enumerate(MegaObjects_slots):
		# old check where actually have selections to look through
		if sel is None:
			continue

		# Collect all the peices of the MegaOIbject, not including the EMPTY locations
		pieces = [(o["name"], o["layer"].lower(), o["coords"][0], o["coords"][1]) for o in sel.objects if o["name"] != "EMPTY"]
		# there is no places within the map
		if not pieces:
			continue

		# Search through the camera window, and collect all of the locations where we could potentially place a root
		for cx in range(map_length):
			for cy in range(map_height):
				# Convert window coords to world coords
				rx, ry = cx + start_x, cy
				if all((n, l, rx + dx, ry + dy) in world for n, l, dx, dy in pieces):
					pres[cx][cy][s] = 1.0

	return pres
def MegaObject_seed(model, state, sel, map_length=40, map_height=15):

	# Sanity check our root is set
	if sel.root_position is None:
		return

	# Find which slot index currently holds this selection
	slot = next((i for i, x in enumerate(state.MegaObjects_slots) if x is sel), None)
	# Selection isn't assigned to a slot... so we just dont do anything
	if slot is None:
		return

	# Convert root position into current window coordinates
	rx, ry = sel.root_position[0] - state.thisStartX, sel.root_position[1]
	# Edge check
	if not (0 <= rx < map_length and 0 <= ry < map_height):
		return

	# ————— MINI TRAINING ————— #
	'''
	Because the option was added in, we essentially need to "train" the model by showing
	the map before and after this selection was placed.
	'''
	# Erase the selection's tiles from a copy of currMap so the model sees an "incomplete" spot
	ctx = state.currMap.copy()
	for o in sel.objects:
		if o["name"] in allNames:
			cx, cy = rx + o["coords"][0], ry + o["coords"][1]
			if 0 <= cx < map_length and 0 <= cy < map_height:
				ctx[cx][cy][allNames.index(o["name"])] = 0
	# now we have a view of the map without our Megatile in it

	# Update the model, and set a default starting value as our seed
	target = model.predict(np.array([ctx]), verbose=0)
	target[0][rx][ry][MegaObjectConfig.SLOT_START + slot] = MegaObjectConfig.SEED_TARGET
	model.fit(np.array([ctx]), target, epochs=3, batch_size=1, verbose=0)
#endregion
