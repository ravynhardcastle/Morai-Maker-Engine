"""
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
 we train it as if the user's next action was placing the entire mega object from its root
"""
# ————— IMPORTS ————— #
# General Imports
from dataclasses import dataclass
from tensorflow.keras import layers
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
	SLOT_START = len(actions)  # how many actions is there
	NUM_ACTIONS = SLOT_START + NUM_SLOTS  # the number of outputs in the model
	# Gets the name of this selected_slot in the actions
	@staticmethod
	def slot_name(s):
		return f"SEL_{s}"
#endregion
# ————— END CONFIG ————— #

# ————— MEGA OBJECT FUNCTIONS ————— #
#region Mega Objects
def MegaObject_reset_slot_weights(model, slot):
	"""
	Re-initializes the weights for a specific action slot
	"""
	# The last convolution has the scores of all the actions, so one slot is one column
	conv = [l for l in model.layers if isinstance(l, layers.Conv2D)][-1]
	k, b = conv.get_weights() # k is (1, 1, filters, NUM_ACTIONS)

	target_idx = MegaObjectConfig.SLOT_START + slot

	# Re-initialize kernel weights
	limit = np.sqrt(6.0 / (k.shape[2] + k.shape[3]))
	k[..., target_idx] = np.random.uniform(-limit, limit, size=k.shape[:3])

	# Reset biases to zero
	b[target_idx] = 0.0

	conv.set_weights([k, b])
def MegaObject_sync_slots(state, model):
	"""
	Updates the available slots
	"""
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
	window = np.concatenate([ctx, np.zeros((map_length, map_height, 1), np.float32)], axis=2) # no recent placements
	target = (rx * map_height + ry) * MegaObjectConfig.NUM_ACTIONS + MegaObjectConfig.SLOT_START + slot
	state.session.append((window, target))
	model.fit(np.array([window]), np.array([target]), epochs=3, batch_size=1, verbose=0)
#endregion
