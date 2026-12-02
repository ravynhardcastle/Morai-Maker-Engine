import argparse
import csv
import json
from scipy.stats import wilcoxon

def same_weights(a: dict[str, dict[int, dict]], b: dict[str, dict[int, dict]], key: str) -> bool:
	# This is a check to figure out if two files have the same weights, which will only happen if every single first turn is the same
	# Technically not fool-proof but close enough
	for level in a:
		first = min(a[level])
		if to_set(a[level][first][key]) != to_set(b[level][first][key]):
			return False
	return True

def load(file_name: str) -> dict[str, dict[int, dict]]:
	recording: dict[str, dict[int, dict]] = {}
	with (open(file_name, "r")) as file:
		for line in file:
			if not line.strip():
				continue
			row = json.loads(line)
			recording.setdefault(row["level"], {})[row["turn"]] = row
	return recording

def to_set(objects: list[dict]) -> set[tuple[str, int, int]]:
	# turns it into just a single set of name and xy per tile
	objects_set: set[tuple[str, int, int]] = set()
	for obj in objects:
		objects_set.add((obj['name'], obj['coords'][0], obj['coords'][1]))
				
	return objects_set

def compare(a: dict[str, dict[int, dict]], b: dict[str, dict[int, dict]], key_a: str = "model", key_b: str = "ai", discounted: bool = False) -> dict:
	overlaps = []
	unions = []
	overlap_percents = []
	edit_distances = []
	jaccard_distances = []
	level_jaccards = []
	matches = 0
	for level in a:
		this_level = []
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
				this_level.append(0)
				continue
			edit_distances.append(edit_distance)
			# Edit distance divided by how many tiles there actually are, basically normalized
			jaccard_distance = edit_distance / len(tiles_a | tiles_b)
			jaccard_distances.append(jaccard_distance)
			this_level.append(jaccard_distance)
		if len(this_level) > 0:
			level_jaccards.append(sum(this_level) / len(this_level))
	avg_edit_distance = sum(edit_distances) / len(edit_distances)
	avg_jaccard_distance = sum(jaccard_distances) / len(jaccard_distances)
	levels_different = sum(1 for jaccard in level_jaccards if jaccard > 0)
	p_value = wilcoxon(level_jaccards).pvalue if levels_different > 0 else 1.0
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

def main():
	parser = argparse.ArgumentParser(description="Evaluates jsonl files of Morai Maker simulations")
	parser.add_argument("-o", "--output", required=False, help="Output results file name", default="evaluation_results")
	parser.add_argument("-f", "--files", required=True, nargs="+", help="The .jsonl files to compare")
	parser.add_argument("-l", "--labels", required=False, nargs="+", help="Readable label of every file")
	
	args = parser.parse_args()
	
	labels = args.labels if args.labels else args.files
	if len(labels) != len(args.files):
		parser.error("Need as many labels as files")
	
	recordings = {}
	
	for file_name, label in zip(args.files, labels):
		recordings[label] = load(file_name)
		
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
	
	with open(args.output + ".csv", "w", newline="") as output_file:
		csv.writer(output_file).writerows(rows)
	print("Saved " + args.output + ".csv")

if __name__ == '__main__':
	main()