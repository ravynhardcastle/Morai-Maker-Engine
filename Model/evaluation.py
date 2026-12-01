import argparse

def main():
	parser = argparse.ArgumentParser(description="Evaluates jsonl files of Morai Maker simulations")
	parser.add_argument("-o", "--output", required=False, help="Output results file name", default="evaluation_results")
	parser.add_argument("-s", "--selections", required=True, help="The file that contains selections")
	parser.add_argument("-ns", "--no_selections", required=True, help="The file that doesn't contain selections")
	args = parser.parse_args()

if __name__ == '__main__':
	main()