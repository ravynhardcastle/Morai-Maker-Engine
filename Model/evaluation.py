import argparse
import csv
import json
from pathlib import Path
from scipy.stats import wilcoxon

def same_weights(a: dict[str, dict[int, dict]], b: dict[str, dict[int, dict]], key: str) -> bool:
	# This is a check to figure out if two files have the same weights, which will only happen if every single first turn is the same
	# Technically not fool-proof but close enough
	for level in a:
		first = min(a[level])
		if to_set(a[level][first][key]) != to_set(b[level][first][key]):
			return False
	return True

def load(file_name: str, study_two_only: bool) -> dict[str, dict[int, dict]]:
	recording: dict[str, dict[int, dict]] = {}
	with (open(file_name, "r")) as file:
		for line in file:
			if not line.strip():
				continue
			row = json.loads(line)
			if study_two_only and not Path(row["level"]).stem.startswith("3"): continue
			
			recording.setdefault(row["level"], {})[row["turn"]] = row
	return recording

def to_set(objects: list[dict]) -> set[tuple[str, int, int]]:
	# turns it into just a single set of name and xy per tile
	objects_set: set[tuple[str, int, int]] = set()
	for obj in objects:
		objects_set.add((obj['name'], obj['coords'][0], obj['coords'][1]))
				
	return objects_set

def player_of(level: str) -> str:
	# playerid-level
	return Path(level).stem.split("-")[0]

def compare(a: dict[str, dict[int, dict]], b: dict[str, dict[int, dict]], key_a: str = "model", key_b: str = "ai", discounted: bool = False) -> dict:
	overlaps = []
	unions = []
	overlap_percents = []
	edit_distances = []
	jaccard_distances = []
	player_jaccards: dict[str, list[float]] = {} # jaccard by player bc i consider each player an independent sample
	matches = 0
	for level in a:
		player = player_jaccards.setdefault(player_of(level), [])
		for turn in a[level]:
			if discounted and turn == min(a[level]):
				continue
			tiles_a: set[tuple[str, int, int]] = to_set(a[level][turn][key_a])
			tiles_b: set[tuple[str, int, int]] = to_set(b[level][turn][key_b])
			if len(tiles_a) == 0 and len(tiles_b) == 0: continue # Don't count completely empty turns
			edit_distance = len(tiles_a ^ tiles_b)
			overlap = len(tiles_a & tiles_b) # Objects suggested in both
			union = len(tiles_a | tiles_b) # Total objects suggested
			overlaps.append(overlap)
			unions.append(union)
			overlap_percents.append(overlap / union)
			if edit_distance == 0: 
				matches += 1
				edit_distances.append(0)
				jaccard_distances.append(0)
				player.append(0)
				continue
			edit_distances.append(edit_distance)
			# Edit distance divided by how many tiles there actually are, basically normalized
			jaccard_distance = edit_distance / len(tiles_a | tiles_b)
			jaccard_distances.append(jaccard_distance)
			player.append(jaccard_distance)
	avg_edit_distance = sum(edit_distances) / len(edit_distances)
	avg_jaccard_distance = sum(jaccard_distances) / len(jaccard_distances)
	player_means = [sum(jaccards) / len(jaccards) for jaccards in player_jaccards.values() if len(jaccards) > 0]
	players_different = sum(1 for jaccard in player_means if jaccard > 0)
	p_value = wilcoxon(player_means).pvalue if players_different > 0 else 1.0
	return {
		"discounted": "Yes" if discounted else "No",
		"turns": len(edit_distances),
		"matches": matches,
		"avg_edit_distance": avg_edit_distance,
		"avg_jaccard_distance": avg_jaccard_distance,
		"p_value": p_value,
		"total_overlap": sum(overlaps) / sum(unions),
		"avg_overlap": sum(overlap_percents) / len(overlap_percents),
	}

def next_state(row: dict) -> set[tuple[str, int, int]]:
	# AI accepteds plus what player added (minus what the removed) is, in practice, what the next turn has
	return (to_set(row["ai_accepted"]) | to_set(row["player_added"])) - to_set(row["player_removed"])

def goodness(recording: dict[str, dict[int, dict]], key: str, partners: list[dict[str, dict[int, dict]]]) -> dict:
	# How much was kept in the final level
	counts: dict[str, list[int]] = {} # name: [suggested, kept]
	player_counts: dict[str, dict[str, list[int]]] = {} # per player

	def count(_name: str, _suggested: set[tuple[str, int, int]], wanted: set[tuple[str, int, int]]):
		counts.setdefault(_name, [0, 0])
		counts[_name][0] += len(_suggested)
		counts[_name][1] += len(_suggested & wanted)
		player_counts.setdefault(player_of(level), {}).setdefault(_name, [0, 0])
		player_counts[player_of(level)][_name][0] += len(_suggested)
		player_counts[player_of(level)][_name][1] += len(_suggested & wanted)

	turns = 0
	for level in recording:
		# all removals for every turn so we can check if we placed objects that have been or will be removed
		removals = {turn: to_set(recording[level][turn]["player_removed"]) for turn in recording[level]}
		for turn in recording[level]:
			row = recording[level][turn]
			suggested = to_set(row[key])
			if len(suggested) == 0: continue
			turns += 1
			removed_later = set().union(*[removals[other] for other in removals if other >= turn])
			removed_before = set().union(*[removals[other] for other in removals if other < turn])
			count("removed later", suggested, removed_later)
			count("removed before", suggested, removed_before)
			count("removed ever", suggested, removed_later | removed_before)
			final = to_set(row["final_level"])
			after = next_state(row)
			ground = {tile for tile in suggested if tile[0] == "Ground"}
			count("final", suggested, final)
			count("next", suggested, after)
			count("ground final", ground, final)
			count("other final", suggested - ground, final)
			count("ground next", ground, after)
			count("other next", suggested - ground, after)
			if len(partners) > 0:
				# What this one uniquely suggested. This is for things like selection vs no selection
				unique = set(suggested)
				for partner in partners:
					unique -= to_set(partner[level][turn][key])
				count("unique final", unique, final)
				count("unique next", unique, after)
				count("unique removed later", unique, removed_later)
				count("unique removed ever", unique, removed_later | removed_before)

	result: dict = {"players": player_counts, "turns": turns, "suggested": counts["final"][0], "unique suggested": counts["unique final"][0] if "unique final" in counts else ""}
	for name in counts:
		result[name] = counts[name][1] / counts[name][0] if counts[name][0] > 0 else 0
	return result

def compare_players(result_a: dict, result_b: dict, name: str) -> list[list]:
	# compare goodness to see if it is better for anyone
	rows = []
	for player in sorted(result_a["players"]):
		a = result_a["players"][player].get(name, [0, 0])
		b = result_b["players"].get(player, {}).get(name, [0, 0])
		if a[0] == 0 or b[0] == 0:
			# there is a player that suggests nothing im p sure
			rows.append([player, a[0], a[1], "", b[0], b[1], "", "Not Enough Data"])
			continue
		share_a = a[1] / a[0]
		share_b = b[1] / b[0]
		better = "A Better" if share_a > share_b else "B Better" if share_a < share_b else "Same"
		rows.append([player, a[0], a[1], share_a, b[0], b[1], share_b, better])
	return rows

def partner_test(player_rows: list[list]) -> list:
	shares_a = [row[3] for row in player_rows if row[7] != "Not Enough Data"]
	shares_b = [row[6] for row in player_rows if row[7] != "Not Enough Data"]
	a_better = sum(1 for row in player_rows if row[7] == "A Better")
	b_better = sum(1 for row in player_rows if row[7] == "B Better")
	p_value = wilcoxon(shares_a, shares_b).pvalue if a_better + b_better > 0 else 1.0
	return [len(shares_a), a_better, b_better, p_value]

def completes(pattern: list[dict], world: set[tuple[str, int, int]], suggested: set[tuple[str, int, int]]) -> bool:
	# Check if this pattern would complete a suggestion anywhere
	tiles = world | suggested
	for name, x, y in suggested:
		for obj in pattern:
			if obj["name"] != name: continue
			anchor_x = x - obj["coords"][0]
			anchor_y = y - obj["coords"][1]
			if all((other["name"], anchor_x + other["coords"][0], anchor_y + other["coords"][1]) in tiles for other in pattern):
				return True
	return False

def selection_usage(recording: dict[str, dict[int, dict]], key: str, suggestions_from: dict[str, dict[int, dict]] | None = None) -> dict:
	# check for every selection thats been made if it finished a selection on any turn
	if suggestions_from is None:
		suggestions_from = recording
	counts = {"positive": [0, 0], "negative": [0, 0]}
	player_counts: dict[str, dict[str, list[int]]] = {} # same thing per player, for the significance test
	for level in recording:
		for turn in recording[level]:
			row = recording[level][turn]
			world = to_set(row["world"])
			suggested = to_set(suggestions_from[level][turn][key])
			for selection in row["selections"]:
				name = "positive" if selection["positive"] else "negative"
				player = player_counts.setdefault(player_of(level), {}).setdefault(name, [0, 0])
				counts[name][0] += 1
				player[0] += 1
				if completes(selection["objects"], world, suggested):
					counts[name][1] += 1
					player[1] += 1
	return {"counts": counts, "players": player_counts}

def main():
	parser = argparse.ArgumentParser(description="Evaluates jsonl files of Morai Maker simulations")
	parser.add_argument("-o", "--output", required=False, help="Output results file name", default="evaluation_results")
	parser.add_argument("-f", "--files", required=True, nargs="+", help="The .jsonl files to compare")
	parser.add_argument("-l", "--labels", required=False, nargs="+", help="Readable label of every file")
	parser.add_argument("--difference", action="store_true", help="Compare the files to each other and to the original AI")
	parser.add_argument("--goodness", action="store_true", help="Check how much of each file's suggestions ended up in the level")
	parser.add_argument("--badness", action="store_true", help="Check how much of each file's suggestions the user removed")
	parser.add_argument("--selections", action="store_true", help="Check if earlier selections show up in later suggestions")
	parser.add_argument("--study_two", action="store_true", help="Filter to only use study 2 data")
	
	args = parser.parse_args()
	
	labels = args.labels if args.labels else args.files
	if len(labels) != len(args.files):
		parser.error("Need as many labels as files")
	if not args.difference and not args.goodness and not args.badness and not args.selections:
		parser.error("Pick --difference, --goodness, --badness or --selections")
	
	recordings = {}
	
	for file_name, label in zip(args.files, labels):
		recordings[label] = load(file_name, args.study_two)

	if args.difference:
		types = {"model": "Model", "model_top": "Model Top"}
		rows = [["Discounted", "Type", "Label A", "Label B", "Turns", "Exact Matches", "Mean Edit Distance", "Mean Jaccard Distance", "Total Overlap", "Mean Overlap", "P-Value"]]

		for label, recording in recordings.items():
			for key in types:
				comparison = compare(recording, recording, key, "ai")
				rows.append([comparison["discounted"], types[key], label, "Original Morai Maker AI", comparison["turns"], comparison["matches"], comparison["avg_edit_distance"], comparison["avg_jaccard_distance"], comparison["total_overlap"], comparison["avg_overlap"], comparison["p_value"]])

		for i in range(len(labels)):
			for j in range(i + 1, len(labels)):
				for key in types:
					discount = same_weights(recordings[labels[i]], recordings[labels[j]], key)
					comparison = compare(recordings[labels[i]], recordings[labels[j]], key, key, discount)
					rows.append([comparison["discounted"], types[key], labels[i], labels[j], comparison["turns"], comparison["matches"], comparison["avg_edit_distance"], comparison["avg_jaccard_distance"], comparison["total_overlap"], comparison["avg_overlap"], comparison["p_value"]])

		with open(args.output + "_difference.csv", "w", newline="") as output_file:
			csv.writer(output_file).writerows(rows)
		print("Saved " + args.output + "_difference.csv")

	if args.goodness or args.badness:
		# AI is the same in every file so just add from any
		results = {"Original Morai Maker AI": goodness(list(recordings.values())[0], "ai", [])}
		for label, recording in recordings.items():
			# We check for same weights which means we're comparing parameters (in this case selections vs no selections but maybe this compares other things later)
			partners = [recordings[other] for other in recordings if other != label and same_weights(recording, recordings[other], "model")]
			results[label] = goodness(recording, "model", partners)

		if args.goodness:
			goodness_rows = [["Label", "Turns", "Suggestions", "Final Level", "Next Turn", "Unique Suggestions", "Unique Final Level", "Unique Next Turn", "Ground Final Level", "Other Final Level", "Ground Next Turn", "Other Next Turn"]]
			for label, result in results.items():
				goodness_rows.append([label, result["turns"], result["suggested"], result["final"], result["next"], result["unique suggested"], result.get("unique final", ""), result.get("unique next", ""), result["ground final"], result["other final"], result["ground next"], result["other next"]])
	
			with open(args.output + "_goodness.csv", "w", newline="") as output_file:
				csv.writer(output_file).writerows(goodness_rows)
			print("Saved " + args.output + "_goodness.csv")
	
		if args.badness:
			# Lower is better here
			badness_rows = [["Label", "Turns", "Suggestions", "Removed Later", "Removed Before", "Removed Ever", "Unique Suggestions", "Unique Removed Later", "Unique Removed Ever"]]
			for label, result in results.items():
				badness_rows.append([label, result["turns"], result["suggested"], result["removed later"], result["removed before"], result["removed ever"], result["unique suggested"], result.get("unique removed later", ""), result.get("unique removed ever", "")])
	
			with open(args.output + "_badness.csv", "w", newline="") as output_file:
				csv.writer(output_file).writerows(badness_rows)
			print("Saved " + args.output + "_badness.csv")
	
		# per player goodness selection vs no selections
		measures = {}
		if args.goodness:
			measures.update({"final": "Final Level", "next": "Next Turn", "unique final": "Unique Final Level", "unique next": "Unique Next Turn",
							 "ground final": "Ground Final Level", "other final": "Other Final Level", "ground next": "Ground Next Turn", "other next": "Other Next Turn"})
		if args.badness:
			measures.update({"removed later": "Removed Later", "removed before": "Removed Before", "removed ever": "Removed Ever",
							 "unique removed later": "Unique Removed Later", "unique removed ever": "Unique Removed Ever"})
		significance_rows = [["Label A", "Label B", "Measure", "Players", "A Higher", "B Higher", "P-Value"]]
		player_rows = [["Label A", "Label B", "Player", "A Final Level", "B Final Level", "Result"]]
		for i in range(len(labels)):
			for j in range(i + 1, len(labels)):
				if not same_weights(recordings[labels[i]], recordings[labels[j]], "model"): continue
				result_a = goodness(recordings[labels[i]], "model", [recordings[labels[j]]])
				result_b = goodness(recordings[labels[j]], "model", [recordings[labels[i]]])
				for name in measures:
					significance_rows.append([labels[i], labels[j], measures[name]] + partner_test(compare_players(result_a, result_b, name)))
				for row in compare_players(result_a, result_b, "final"):
					result = labels[i] + " Better" if row[7] == "A Better" else labels[j] + " Better" if row[7] == "B Better" else row[7]
					player_rows.append([labels[i], labels[j], row[0], row[3], row[6], result])

		with open(args.output + "_significance.csv", "w", newline="") as output_file:
			csv.writer(output_file).writerows(significance_rows)
		print("Saved " + args.output + "_significance.csv")

		if args.goodness:
			with open(args.output + "_players.csv", "w", newline="") as output_file:
				csv.writer(output_file).writerows(player_rows)
			print("Saved " + args.output + "_players.csv")

	if args.selections:
		# Do selections actually show up lol
		# also have baselines to prove that it's not just luck
		selection_rows: list = [["Label", "Baseline", "Type", "Active Selections", "Completed Share", "Baseline Completed Share", "Players", "Model Higher", "Baseline Higher", "P-Value"]]
		for label, recording in recordings.items():
			# Files without any selections are only used as baselines (.get because older recordings dont have the field at all)
			if not any(recording[level][turn].get("selections") for level in recording for turn in recording[level]): continue
			model_usage = selection_usage(recording, "model")
			baselines = {"Original Morai Maker AI": selection_usage(recording, "ai")}
			for other in recordings:
				if other != label and same_weights(recording, recordings[other], "model"):
					baselines[other] = selection_usage(recording, "model", recordings[other])
			for baseline, baseline_usage in baselines.items():
				for name in ["positive", "negative"]:
					active, completed = model_usage["counts"][name]
					baseline_completed = baseline_usage["counts"][name][1]
					test = partner_test(compare_players(model_usage, baseline_usage, name))
					selection_rows.append([label, baseline, name.capitalize(), active, completed / active if active > 0 else "", baseline_completed / active if active > 0 else ""] + test)

		with open(args.output + "_selections.csv", "w", newline="") as output_file:
			csv.writer(output_file).writerows(selection_rows)
		print("Saved " + args.output + "_selections.csv")

if __name__ == '__main__':
	main()