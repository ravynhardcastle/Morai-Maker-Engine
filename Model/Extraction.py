# ————— IMPORTS ————— #
from pathlib import Path
from tile_config import allNames, tile_sizes
import copy
# ————— END IMPORTS ————— #

# ————— CONSTANTS ————— #
# data 1
data_path = Path(__file__).resolve().parent.parent / "Pretraining" / "AgentTraining" / "Log Data"
testNames = ['0215', '1206', '2114', '2005', '1204', '2101', '2001', '1200', '1002', '1203', '0103', '3310', '0114',  '0200', '3312', '2112', '2111', '1111', '0213', '0110']

scores_path = Path(__file__).resolve().parent.parent / "Pretraining" / "AgentTraining" / "totalResults.csv"
# ————— END CONSTANTS ————— #

'''
Notes to self:

Game Starts on the players turn!

Ended Turn:  time = 46.3905 Marks the end (MARKS THE END OF THE PLAYERS TURN, AND THE START OF THE AI TURN

Player Turn:  time = 21.63811 Marks the end of AI turn, and the START of the Player Turn

Placing tile on existing tile deletes it

'''

'''
Extraction format:
Dictionary of x (int): Dictionary of...
	...y (int): List of...
		...Object name indexes (int)

'''

def main():
	print(extract_levels())

def extract_levels(path = data_path, split: list[str] | None = None):
	if split is None:
		# If you don't specify a split, it does all of them
		split = []
	levels = {}
	for file_name in path.glob('*/*.txt'):
		content = []
		with open(file_name) as file:
			content = file.readlines()
		if len(content) == 0: continue
		if not "Start" in content[0]: continue
		level_name = file_name.relative_to(path)
		if len(split) > 0 and level_name.stem.split("-")[0] not in split: continue
		levels[level_name] = {}
		content = [x.strip() for x in content]
		objects: dict[int, dict[int, list[int]]] = {} # Always the most recent rep of level
		player_actions: list[dict[int, dict[int, list[int]]]] = [{}] # What was added to the level by the player every turn
		ai_actions: list[dict[int, dict[int, list[int]]]] = [{}]
		ai_accepteds: list[dict[int, dict[int, list[int]]]] = [{}]
		ai_removals: list[dict[int, dict[int, list[int]]]] = [{}]
		player_removals: list[dict[int, dict[int, list[int]]]] = [{}]
		additions: list[int] = [] # Additions per turn
		removals: list[int] = [] # Removals per turn
		state: list[dict[int, dict[int, list[int]]]] = [] # Objects rep per turn
		turn = 0
		player_control = True
		prev_line = None
		design_mode = True
		last_hit = 0
		placements = [] # every player placement as a bunch of tuples like (last level, last 10, (x, y, tile)), for context
		recent = []

		def finalize_turn():
			ai_accepteds[turn] = copy.deepcopy(ai_actions[turn])

			current_additions = 0
			for x in ai_actions[turn].keys():
				for y in ai_actions[turn][x]:
					current_additions += len(ai_actions[turn][x][y])
			additions.append(current_additions)

			current_removals = 0
			for x in ai_removals[turn].keys():
				for y in ai_removals[turn][x]:
					current_removals += len(ai_removals[turn][x][y])
					for removal in ai_removals[turn][x][y]:
						remove_entry(ai_accepteds, turn, x, y, removal)
			removals.append(current_removals)

		def remove_tile(x: int, y: int, index: int):
			objects[x][y].remove(index)
			if len(objects[x][y]) == 0:
				objects[x].pop(y)
			if len(objects[x]) == 0:
				objects.pop(x)
			if x in player_actions[turn].keys() and y in player_actions[turn][x].keys() and index in player_actions[turn][x][y]:
				remove_entry(player_actions, turn, x, y, index)
			else:
				if not x in player_removals[turn]:
					player_removals[turn][x] = {}
				if not y in player_removals[turn][x]:
					player_removals[turn][x][y] = []
				player_removals[turn][x][y].append(index)
			if x in ai_actions[turn].keys() and y in ai_actions[turn][x].keys() and index in ai_actions[turn][x][y]:
				# Store the removal in the list of rejected AI suggestions
				if not x in ai_removals[turn]:
					ai_removals[turn][x] = {}
				if not y in ai_removals[turn][x]:
					ai_removals[turn][x][y] = []
				ai_removals[turn][x][y].append(index)

		for i, line in enumerate(content):
			if line == prev_line: continue # sometimes theres a bug with double clicks I think
			repeated = i + 1 < len(content) and content[i + 1] == line
			prev_line = line
			if not design_mode and last_hit > 0 and "time = " in line:
				if float(line.split("time = ")[-1]) > last_hit:
					design_mode = True
			if ("Added" in line or "Remove" in line) and " at " in line:
				if not design_mode:
					continue
				subline = line[line.find(" ") + 1:]
				at_start = subline.find(" at ")
				name_of_addition = subline[:at_start]
				addition_index = allNames.index(name_of_addition)

				subline = subline[at_start + 4:]
				index_time_split = subline.split(":  ")
				index_string = index_time_split[0]
				index_split = index_string.split(", ")
				x = int(index_split[0])
				y = int(index_split[1])

				if player_control:
					if repeated or "Remove" in line: # The only time repetitions happen is when you're deleting a big block
						# Deleting a big object by clicking a part that isn't its bottom left logs where you clicked
						x, y = find_bottom_left(objects, x, y, addition_index)
					if x in objects.keys() and y in objects[x].keys() and addition_index in objects[x][y]:
						# If the object already exists, trying to add it again is actually removing it
						remove_tile(x, y, addition_index)
					elif "Added" in line:
						placements.append((copy.deepcopy(objects), recent[-10:], (x, y, addition_index)))
						recent.append((x, y))
						if not x in objects.keys():
							objects[x] = {}
						if not y in objects[x].keys():
							objects[x][y] = []
						objects[x][y].append(addition_index)

						if not x in player_actions[turn].keys():
							player_actions[turn][x] = {}
						if not y in player_actions[turn][x].keys():
							player_actions[turn][x][y] = []


						player_actions[turn][x][y].append(addition_index)

						if x in ai_removals[turn].keys() and y in ai_removals[turn][x].keys() and addition_index in ai_removals[turn][x][y]:
							# Remove the removal since we're not removing it anymore (this makes sense)
							remove_entry(ai_removals, turn, x, y, addition_index)
				else:
					if not x in objects.keys():
						objects[x] = {}
					if not y in objects[x].keys():
						objects[x][y] = []
					if not addition_index in objects[x][y]:
						objects[x][y].append(addition_index)

					if not x in ai_actions[turn].keys():
						ai_actions[turn][x] = {}
					if not y in ai_actions[turn][x].keys():
						ai_actions[turn][x][y] = []
					ai_actions[turn][x][y].append(addition_index)
			elif "Ended Turn" in line and player_control:
				player_control = False
				state.append(copy.deepcopy(objects))

				finalize_turn()

				player_actions.append({})
				ai_actions.append({})
				ai_removals.append({})
				player_removals.append({})
				ai_accepteds.append({})
				turn += 1
			elif "Starting Run" in line:
				player_control = True
				design_mode = False
				last_hit = 0
			elif "Grid Cleared" in line:
				if not design_mode:
					last_hit = float(line.split("time = ")[-1])
				else:
					for x in list(objects.keys()):
						for y in list(objects[x].keys()):
							for index in list(objects[x][y]):
								remove_tile(x, y, index)
			elif "Player Turn" in line:
				player_control = True

		state.append(copy.deepcopy(objects))
		if player_control:
			finalize_turn()

		levels[level_name] = {
			"final_level": objects,
			"state": state,
			"additions": additions,
			"removals": removals,
			"player_actions": player_actions,
			"ai_actions": ai_actions,
			"ai_accepteds": ai_accepteds,
			"ai_removals": ai_removals,
			"player_removals": player_removals,
			"placements": placements
		}

	return levels

def remove_entry(curr_list: list[dict[int, dict[int, list[int]]]], turn: int, x: int, y: int, index: int):
	curr_list[turn][x][y].remove(index)
	if len(curr_list[turn][x][y]) == 0:
		curr_list[turn][x].pop(y)
	if len(curr_list[turn][x]) == 0:
		curr_list[turn].pop(x)

def find_bottom_left(objects: dict[int, dict[int, list[int]]], x: int, y: int, index: int) -> tuple[int, int]:
	width, height = tile_sizes.get(allNames[index], (1, 1))
	for dx in range(width):
		for dy in range(height):
			if x - dx in objects and y - dy in objects[x - dx] and index in objects[x - dx][y - dy]:
				return x - dx, y - dy
	return x, y

if __name__ == "__main__":
	main()