extends Node
const TCP_IP: String = "127.0.0.1"
const PORT: int = 8039
const RECEIVE_BYTES: int = 0
var server: StreamPeerTCP
var pending: Array
var last_status: int = StreamPeerTCP.STATUS_NONE
var bHasSentCache:bool = false
var tile_size: int
var grid_size: Vector2i

var object_sizes: Dictionary[StringName, Vector2i] # Object size by RL name
var rl_name_to_placeable: Dictionary[StringName, TileMapPattern]
var rl_name_scene: Dictionary[StringName, bool] # Whether or not a tile is a scenes

var fg_objects: Array[StringName] # List of objects that are in the foreground

signal receive_suggestion(tile: StringName, coords: Vector2i)
signal receive_removal(tile: StringName, coords: Vector2i)
signal receive_camera(x: int)
signal receive_selection(rect: Rect2i, positive: bool, guess: bool) # Guess is whether or not it's sent from eval
signal receive_clear_selections
signal receive_resize(size: Vector2i)
signal player_turn
var last_suggestion: Array[Dictionary] # Most recent suggestion given
var turn_actions: Array # the user's placements this turn

signal end_turn
signal clear

var selected_tile: EditorTile:
	set(new_tile):
		if selected_tile:
			selected_tile.selected = false
		if new_tile:
			new_tile.selected = true
		selected_tile = new_tile
		
func _ready() -> void:
	server = StreamPeerTCP.new()
	#var connection: int = server.connect_to_host("localhost", PORT) # this defaults to an IPV6 address, which im not sure if we wanna use? commenting out for now
	var connection: int = server.connect_to_host(TCP_IP, PORT)
	print(connection)
	print(server.get_connected_host())
	print(server.get_connected_port())
	server.set_no_delay(true)
	server.big_endian = true
	
func _process(_delta: float) -> void:
	server.poll()
	var status := server.get_status()
	# If it's not connected yet, wait, and once it gets connected, send whatever didnt get sent earlier
	if status != last_status:
		last_status = status
		if status == StreamPeerTCP.STATUS_CONNECTED and !pending.is_empty():
			send_state.callv(pending)
			pending.clear()

	
	# —————————————————————————————————————————————————————————————————————
	# ————— Division for where the Godot will be listening for data ————— #
	# Ensure we are still connected to the server
	if (status != StreamPeerTCP.STATUS_CONNECTED): return
	# attempt to recieve bytes from the server
	if (not server.get_available_bytes()): return
	# Get the lengto of the packet we recieved 
	var packet_length := server.get_u32()
	var res := server.get_data(packet_length)
	# check for the code of the recieved data
	if (not res[0] == OK): return
	# By this point, we know we have recieved valid data. lets read it
	var json_string = res[1].get_string_from_utf8()
	var data = JSON.parse_string(json_string)
	if (data is Dictionary):
		# For now im just looking for my 'msg' key, as thats all im sending LOL
		var msg = data.get("msg")
		if (msg): print(msg)
		
		var suggestions = data.get("suggestions")
		if (suggestions): _on_receive_suggestion(suggestions)
		
		var removals = data.get("remove")
		if (removals): _on_receive_removal(removals)
		
		var camera_x = data.get("camera")
		if (camera_x != null): receive_camera.emit(int(camera_x))
		
		var end_turn_python = data.get("end_turn")
		if end_turn_python: end_turn.emit()
		
		var clear_python = data.get("clear")
		if clear_python: clear.emit()

		var selections_python = data.get("selections")
		if selections_python: _on_receive_selections(selections_python)
		
		var clear_selections = data.get("clear_selections")
		if clear_selections: receive_clear_selections.emit()
		
		var resize_python = data.get("resize")
		if resize_python: receive_resize.emit(Vector2i(resize_python[0], resize_python[1]))
	else:
		print("[Client] Failed to read server sent data")
		
	# —————————————————————————————————————————————————————————————————————
	
	

func _on_receive_suggestion(suggestion: Array) -> void:
	# YIPPIE here you go!
	# this SHOULD be called with the following:
	'''
	a List<Dict<>> where:
		"coords" : (int, int), (x,y), the coordinates of the suggestion
		"name" : str, the name of the suggestion (from allNames / cache. w/e we end up sticking with)
		"size" : (int, int), (width, height), the size of the tile from the cache... we prolly dont need to send this but yeah
	'''
	# is it fully correct.objects_list[suggest.object_index].name == suggest... I was tired and didnt test everything, but for now lets just assume working until proven otherwise ( ͡° ͜ʖ ͡°)
	# if its helpful, I was thinking this could also send if its a fg or bg suggestion, just to make that very obvious
	print("[Client] We received a suggestion from the server")
	print(suggestion)
	print("——————————————————————————————————————————————————")
	last_suggestion = [] # Empty it out, it gets defined in tile_map.gd
	for suggest: Dictionary in suggestion:
		var tile: StringName = suggest.name
		var coords: Vector2i = Vector2i(suggest.coords[0], grid_size.y - 1 - suggest.coords[1]) # Flip y-axis since python operates 0, 0 on bottom left
		receive_suggestion.emit(tile, coords)
	player_turn.emit()
	
func _on_receive_removal(removal: Array) -> void:
	for remove: Dictionary in removal:
		var tile: StringName = remove.name
		var coords: Vector2i = Vector2i(remove.coords[0], grid_size.y - 1 - remove.coords[1])
		receive_removal.emit(tile, coords)

func _on_receive_selections(selections: Array) -> void:
	for selection: Dictionary in selections:
		# Flip y-axis for reason said below
		var rect: Rect2i = Rect2i(int(selection.position[0]), grid_size.y - 1 - int(selection.position[1]), int(selection.size[0]), int(selection.size[1]))
		receive_selection.emit(rect, selection.positive, selection.get("guess", false))
		
func send_state(objects_list: Array[Dictionary], occupied_fg_grid: Array[Array], occupied_bg_grid: Array[Array], selections_list: Array[Dictionary], camera_position: int) -> void: # info in tile_map.gd
	print("Sending game state to python server for calculation")
	# Importantly, we flip the y-axis when sending to python, since it's expecting 0, 0 to be bottom left

	# If our status is messed up, save what we have rn into pending
	if server.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		pending = [objects_list, occupied_fg_grid, occupied_bg_grid, selections_list, camera_position]
		return
	
	# We need to convert the Vector2i's to arrays or else they'll just send as strings
	var objects: Array
	for object in objects_list:
		var clone: Dictionary = object.duplicate()
		clone[&"coords"] = [-1, -1]
		if object.has(&"coords"):
			var coords: Vector2i = object[&"coords"]
			clone[&"coords"] = [coords.x, grid_size.y - 1 - coords.y]
		objects.append(clone)
	
	var selections: Array[Dictionary] # "size": [x, y] Array; "position": [x, y] Array; "positive": Bool
	for selection in selections_list:
		var new: Dictionary
		var rect: Rect2i = selection[&"selection"]
		new["size"] = [floori(rect.size.x as float / tile_size), floori(rect.size.y as float/tile_size)]
		new["position"] = [floori(rect.position.x as float/tile_size), grid_size.y - 1 - floori(rect.position.y as float/tile_size)]
		new["positive"] = selection[&"positive"] # true or false
		new["guess"] = selection[&"guess"]
		# Check the cached stuff inside the selection
		new["objects"] = selection[&"objects"].map(func(object): return {"name": object.name, "coords": [object.coords.x, grid_size.y - 1 - object.coords.y], "layer": object.layer})
		new["empty"] = selection[&"empty"].map(func(cell): return [cell.x, grid_size.y - 1 - cell.y])
		selections.append(new)
		
	print(selections)

	# —————————————————————————————————————————————————————————————————————
	# ————— Ensure that we only send the cache information once ————— #
	# Yeah I know there is a better way to do this, but this is what im doing LOL
	var data: Dictionary = {}
	if (not bHasSentCache):
		data = {"objects": objects, "fg": occupied_fg_grid, "bg": occupied_bg_grid, "selections": selections, "camera": camera_position, "cache": object_sizes, "fg_objects": fg_objects}
		bHasSentCache = true
	else:
		data = {"objects": objects, "fg": occupied_fg_grid, "bg": occupied_bg_grid, "selections": selections, "camera": camera_position}
	# —————————————————————————————————————————————————————————————————————
	data["actions"] = turn_actions
	turn_actions = []
	var json: String = JSON.stringify(data)
	var bytes: PackedByteArray = json.to_utf8_buffer()
	
	server.big_endian = true
	server.put_u32(bytes.size())
	server.put_data(bytes)
	server.get_data(RECEIVE_BYTES) # TODO: Do something with this
