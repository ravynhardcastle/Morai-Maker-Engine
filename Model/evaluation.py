import argparse
import json


def main():
	parser = argparse.ArgumentParser(description="Evaluates jsonl files of Morai Maker simulations")
	parser.add_argument("-o", "--output", required=False, help="Output results file name", default="evaluation_results")
	parser.add_argument("-s", "--selections", required=True, help="The file that contains selections")
	parser.add_argument("-ns", "--no_selections", required=True, help="The file that doesn't contain selections")
	
	args = parser.parse_args()

	with open(args.selections, "r") as selections_file:
		selections = [json.loads(line) for line in selections_file]

	with open(args.no_selections, "r") as no_selections_file:
		no_selections = [json.loads(line) for line in no_selections_file]
	
	print(selections)

if __name__ == '__main__':
	main()