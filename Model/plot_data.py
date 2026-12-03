import argparse
import csv
import plotly.graph_objects as go

def difference_chart(rows: list[dict]) -> go.Figure:
	comparisons = [row["Label A"] + " vs " + row["Label B"] for row in rows]
	distances = [float(row["Mean Jaccard Distance"]) for row in rows]

	figure = go.Figure()
	figure.add_bar(x=comparisons, y=distances, marker_color="#4a86e8", width=0.4)
	figure.update_layout(
		font=dict(size=24),
		title="Differences",
		xaxis=dict(tickfont=dict(size=30)),
		yaxis=dict(title="Mean Jaccard distance (0 = identical)", range=[0, 1]),
	)
	return figure

def goodness_chart(rows: list[dict]) -> go.Figure:
	comparisons = [row["Label"] for row in rows]

	def value(row: dict, name: str) -> float:
		return float(row["Unique " + name]) if row["Unique " + name] != "" else float(row[name])

	figure = go.Figure()
	figure.add_bar(name="Final Level", x=comparisons, y=[value(row, "Final Level") for row in rows], marker_color="#93c47d")
	figure.add_bar(name="Next Turn", x=comparisons, y=[value(row, "Next Turn") for row in rows], marker_color="#38761d")
	figure.update_layout(
		barmode="group",
		bargap=0.4,
		font=dict(size=24),
		title="Goodness (Higher = Better)",
		xaxis=dict(tickfont=dict(size=30)),
		yaxis=dict(title="Percentage of Suggestions Kept", range=[0, 1]),
	)
	return figure

def badness_chart(rows: list[dict]) -> go.Figure:
	comparisons = [row["Label"] for row in rows]

	removed = [float(row["Removed Ever"]) for row in rows]

	figure = go.Figure()
	figure.add_bar(x=comparisons, y=removed, marker_color="#e06666", width=0.4)
	figure.update_layout(
		font=dict(size=24),
		title="Badness (Lower = Better)",
		xaxis=dict(tickfont=dict(size=30)),
		yaxis=dict(title="Percentage of Suggestions Removed Ever", range=[0, 1]),
	)
	return figure

def selections_chart(rows: list[dict]) -> go.Figure:
	positive_row = [row for row in rows if row["Type"] == "Positive"][0]
	negative_row = [row for row in rows if row["Type"] == "Negative"][0]
	comparisons = ["Selections Model", "No Selections Model", "OG Morai Maker AI"]
	positive_values = [float(positive_row["Completed Share"]), float(positive_row["No Selections Completed Share"]), float(positive_row["OG AI Completed Share"])]
	negative_values = [float(negative_row["Completed Share"]), float(negative_row["No Selections Completed Share"]), float(negative_row["OG AI Completed Share"])]

	figure = go.Figure()
	figure.add_bar(name="Positive", x=comparisons, y=positive_values, marker_color="#6aa84f")
	figure.add_bar(name="Negative", x=comparisons, y=negative_values, marker_color="#cc0000")
	figure.update_layout(
		barmode="group",
		bargap=0.4,
		font=dict(size=24),
		title="Percentage of Selections Totally Suggested/Not Suggested (Higher/Lower is Better for Positive/Negative)",
		xaxis=dict(tickfont=dict(size=30)),
		yaxis=dict(title="Percentage of Selections Totally Suggested/Not Suggested", range=[0, 1]),
	)
	return figure

def main():
	parser = argparse.ArgumentParser(description="Parse csv charts")
	parser.add_argument("-o", "--output", required=False, help="Output chart file name", default="evaluation_chart")
	parser.add_argument("-f", "--files", required=True, nargs="+", help="The .csv files from evaluation.py to chart")
	parser.add_argument("--difference", action="store_true", help="Chart the mean jaccard distance from a difference.csv")
	parser.add_argument("--goodness", action="store_true", help="Chart the goodness from a goodness.csv")
	parser.add_argument("--badness", action="store_true", help="Chart the badness from a badness.csv")
	parser.add_argument("--selections", action="store_true", help="Chart the selections from a selections.csv")

	args = parser.parse_args()

	if not args.difference and not args.goodness and not args.badness and not args.selections:
		parser.error("Pick --difference, --goodness, --badness, or --selections")

	rows = []
	for file_name in args.files:
		with open(file_name, "r", newline="") as file:
			rows += list(csv.DictReader(file))

	if args.difference:
		figure = difference_chart(rows)
		figure.write_html(args.output + "_difference.html")
		print("Saved " + args.output + "_difference.html")
		
	if args.goodness:
		figure = goodness_chart(rows)
		figure.write_html(args.output + "_goodness.html")
		print("Saved " + args.output + "_goodness.html")

	if args.badness:
		figure = badness_chart(rows)
		figure.write_html(args.output + "_badness.html")
		print("Saved " + args.output + "_badness.html")
		
	if args.selections:
		figure = selections_chart(rows)
		figure.write_html(args.output + "_selections.html")
		print("Saved " + args.output + "_selections.html")

if __name__ == "__main__":
	main()
