'''

Please note:
This code is using pre-training data which is not "public" and thus this code is available, but it refers to .csv and .txt
files which are in hidden folder.
'''

# ————— IMPORTS ————— #
#region Imports
import random
from pathlib import Path
import csv
import numpy as np
from tqdm.keras import TqdmCallback
# Personal File Imports
from tile_config import allNames, actions
from Server import server_build_model, MODEL_PATH
from Extraction import extract_levels, data_path, testNames, scores_path
#endregion
# ————— END IMPORTS ————— #


# ————— CONSTANTS ————— #

# ————— END CONSTANTS ————— #



# ————— DATA LOADING ————— #
#region Data Loading
def load_final_scores():
	'''
	Taken from yalini_test.py
	'''
	finalScores = {}
	with open(scores_path, "r", newline="") as source:
		reader = csv.reader(source)
		readRow = False
		for row in reader:
			if readRow:
				score = float(row[8])
				playerID = row[0]
				if len(playerID) == 3:
					playerID = "0" + playerID
				finalScores[playerID + "-1"] = score
				finalScores[playerID + "-2"] = -1 * score
			readRow = True

	finalScores["2106-2b"] = -1
	return finalScores
def to_vectors(cells):
	vectors = {}
	for x in cells:
		vectors[x] = {}
		for y in cells[x]:
			vectors[x][y] = [1 if i in cells[x][y] else 0 for i in range(len(allNames))]
	return vectors
def load_training_examples_by_player(finalScores):
	'''
	taken from yalini_test.py / test.py
	'''
	gamma = 0.1
	SARSAS = [] # lowkey im still trying to figure out what this word is
	trainingExamplesByPlayer = {}
	levels = extract_levels()
	for file_name in levels:
		level = levels[file_name]
		thisSequence = []
		for turn in range(len(level["state"])):
			if turn == len(level["state"]) - 1 and len(level["ai_actions"][turn]) == 0:
				continue
			s1 = to_vectors(level["state"][turn - 1]) if turn > 0 else {}
			a1 = to_vectors(level["ai_actions"][turn])
			s2 = to_vectors(level["state"][turn])
			thisSequence.append([s1, a1, s2])

		if len(thisSequence) > 0:
			# Determine training values
			#splits = str(file_name).split("/")
			#splits2 = splits[-1].split(".")
			playerID = file_name.stem
			thisScore = 0
			if playerID in finalScores.keys():
				thisScore = finalScores[playerID]

			trainingSequence = []
			for j in range(0, len(thisSequence)):
				currSequence = thisSequence[len(thisSequence) - 1 - j]

				# Initialize
				X = []  # Current full level
				Y = []  # Additions
				for x in range(0, 100):
					column = []
					columnY = []
					for y in range(0, 15):
						columnY.append([0] * len(actions))
						column.append([0] * len(allNames))
					X.append(column)
					Y.append(columnY)

				# Copy over state
				for x in currSequence[0].keys():
					for y in currSequence[0][x].keys():
						X[x][y] = currSequence[0][x][y]

				# Determine addition weights
				for x in currSequence[1].keys():
					for y in currSequence[1][x].keys():
						after = currSequence[2].get(x, {}).get(y, [0] * len(allNames))
						noAction = True
						for z in range(0, actions.index("PLACEHOLDER")): # Stop at the placeholder tile
							# Found an action
							if currSequence[1][x][y][z] == 1:
								noAction = False
								reward = 0
								if j == 0:
									reward = thisScore
								# Did player delete what the AI Added
								if not currSequence[1][x][y][z] == after[z]:
									reward -= 0.1

								value = reward
								if not j == 0:
									value += (gamma ** j) * max(trainingSequence[-1][1][x][y])

								Y[x][y][z] = value

						if noAction:
							# Handle emptiness
							# We added nothing, was that right?
							reward = 0
							if j == 0:
								reward = thisScore
							# Did player change anything
							if not currSequence[1][x][y] == after:
								reward -= 0.1
							value = reward
							if not j == 0:
								value += (gamma ** j) * max(trainingSequence[-1][1][x][y])
							Y[x][y][z] = value
				trainingSequence.append([X, Y])
			SARSAS.append(thisSequence)
			splits = playerID.split("-")
			playerIDForReal = splits[0]
			if not playerIDForReal in trainingExamplesByPlayer:
				trainingExamplesByPlayer[playerIDForReal] = []
			trainingExamplesByPlayer[playerIDForReal].append(trainingSequence)

	return trainingExamplesByPlayer
def create_training_test_split(trainingExamplesByPlayer):
	'''
	taken from yalini_test.py / test.py
	'''
	finalTrainingSet = []
	finalTestingSet = []
	totalTestNumber = int(len(trainingExamplesByPlayer.keys()) * 0.2) #Train: 880, Test: 176
	for key in trainingExamplesByPlayer.keys():
		if not key in testNames:
			for xy in trainingExamplesByPlayer[key]:
				finalTrainingSet += xy
		else:
			for xy in trainingExamplesByPlayer[key]:
				finalTestingSet += xy
	return finalTrainingSet, finalTestingSet
def construct_training_windows(finalTrainingSet):
	'''
	Taken from yalini_test.py / test.py
	'''
	trainX = []
	trainY = []
	full_map_width = 100
	full_map_height = 15
	window_width = 40
	for xy in finalTrainingSet:
		largeX = xy[0]
		largeY = xy[1]

		minPointX = 1000 # Higher, so we can easily beat it
		maxPointX = 0  # Lower, so we can easily beat it
		for x in range(0, full_map_width):
			for y in range(0, full_map_height):
				maxValue = max(largeY[x][y])
				minValue = min(largeY[x][y])
				maxValueIndex = largeY[x][y].index(maxValue)
				minValueIndex = largeY[x][y].index(minValue)
				if (maxValue>0 and maxValueIndex<len(actions)-1) or (minValue<0 and minValueIndex<len(actions)-1):
					if x<minPointX:
						minPointX = x
					if x>maxPointX:
						maxPointX = x

		if minPointX == 1000:
			# Pick a random position
			finalx = []
			finaly = []
			randXStart = random.randint(0, full_map_width - window_width)
			for x in range(randXStart, randXStart + window_width):
				column = []
				columny = []
				for y in range(0, full_map_height):
					column.append(list(largeX[x][y]))
					columny.append(list(largeY[x][y]))
				finalx.append(column)
				finaly.append(columny)
			trainX.append(finalx)
			trainY.append(finaly)
		else:
			if (maxPointX - minPointX) > window_width:
				for i in range(0, (maxPointX - minPointX) - window_width):
					finalx = []
					finaly = []
					for x in range(i, i + window_width):
						column = []
						columny = []
						for y in range(0, full_map_height):
							column.append(list(largeX[x][y]))
							columny.append(list(largeY[x][y]))
						finalx.append(column)
						finaly.append(columny)
					trainX.append(finalx)
					trainY.append(finaly)
			else:
				# Center on this point
				midPoint = int(minPointX + (maxPointX - minPointX) / 2)
				if midPoint + 20 >= full_map_width:
					midPoint -= (midPoint + 20) - full_map_width
				if midPoint - 20 < 0:
					midPoint = 20#+= -1 * midPoint - 20 [OLD THAT IM CHANGING]
				finalx = []
				finaly = []
				for x in range(midPoint - 20, midPoint + 20):
					column = []
					columny = []
					for y in range(0, full_map_height):
						column.append(list(largeX[x][y]))
						columny.append(list(largeY[x][y]))
					finalx.append(column)
					finaly.append(columny)
				trainX.append(finalx)
				trainY.append(finaly)

	trainX = np.array(trainX, dtype=np.float32)
	trainY = np.array(trainY, dtype=np.float32)
	trainX = np.reshape(trainX, (-1, window_width, full_map_height, len(allNames)))
	trainY = np.reshape(trainY, (-1, window_width, full_map_height, len(actions)))
	return trainX, trainY

def load_datasets():
	finalScores = load_final_scores()
	trainingExamplesByPlayer = load_training_examples_by_player(finalScores)
	finalTrainingSet, finalTestingSet = create_training_test_split(trainingExamplesByPlayer)
	trainX, trainY = construct_training_windows(finalTrainingSet)
	testX, testY = construct_training_windows(finalTestingSet)
	return trainX, trainY, testX, testY
#endregion
# ————— END DATA LOADING ————— #





# ————— PUBLIC API ————— #
def pre_training(force_train: bool = False):

	if MODEL_PATH.exists() and not force_train:
		print("[Pretraining] We already have a model, we are not re-training")
		return

	finalScores = load_final_scores()
	trainingExamplesByPlayer = load_training_examples_by_player(finalScores)
	finalTrainingSet, finalTestingSet = create_training_test_split(trainingExamplesByPlayer)
	trainX, trainY = construct_training_windows(finalTrainingSet)
	# build the model with the same code as before
	model = server_build_model()
	model.fit(x=trainX,
			  y=trainY,
			  epochs=8,
			  batch_size=32,
			  shuffle=True,
			  verbose=0,
			  callbacks=[TqdmCallback(verbose=1)])

	# Server.py loads this same path on startup
	Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
	model.save_weights(MODEL_PATH)
	print(f"Saved {MODEL_PATH}")
# ————— END PUBLIC API ————— #



def main():
	pre_training()


if __name__ == '__main__':
	main()