# TODO: Make changing tabs have an animation

extends Node2D

signal level_resized(size: Vector2i)

const MIN_WIDTH: int = 40

@export_category("Editable Values")
@export var camera_move_speed: float
@export var ai_suggestion_colour: Color
@export var ai_delay: float

@export_category("Nodes")
@export var layers: Array[TileMapLayer]
@export var camera: Camera2D
@export var grid: Node2D
@export var camera_selection_sprite: Sprite2D
@export var shadow_viewport: SubViewport
@export var shadow_rect: ColorRect
@export var selection_highlight: Node2D
@export var cursor_collider: Area2D
@export var error_highlight: AnimationPlayer
@export var error_cooldown: Timer
@export var selecting_box: Node2D
@export var background: ColorRect
@export var name_popup: PopupPanel
@export var file_name: LineEdit
@export var save_file: FileDialog
@export var load_file: FileDialog
@export var start_popup: PopupPanel
@export var timer: Timer
@export var thinking_panel: Panel
@onready var fg_layer:TileMapLayer = layers[layers.find_custom(func(layer): return layer.name == "ForegroundLayer")]
@onready var bg_layer:TileMapLayer = layers[layers.find_custom(func(layer): return layer.name == "BackgroundLayer")]
@onready var grid_size: Vector2i = fg_layer.get_used_rect().size - Vector2i(2, 19) # Remove padding, there's some top padding
@onready var tile_size: int = fg_layer.tile_set.tile_size.x
var objects_list: Array[Dictionary] # of which the dictionary contains Name: Name, Coords: Vector2i and Layer: FG or Layer: BG
var deleted_objects: Array[int] # an array of indexes of objects_list that are currently empty from deletion
var occupied_fg_grid: Array[Array] # Each array contains an int that is just the index of the thing in the objects list
var occupied_bg_grid: Array[Array]
var last_object_index: int # The last index for a placed object
var preference_selecting: bool
var selecting: bool
var selection_positive: bool
var selection_start: Vector2i
var selection_end: Vector2i
var selections: Array[Dictionary] # Dictionary is like "selection": Rect2i "positive": bool
var timer_seconds: int
var time: float: # Readonly
	get:
		return (timer.wait_time - timer.time_left) + timer_seconds
	set(value):
		pass # Readonly
	
var thinking: bool
	
var pending_suggestions: Array[Dictionary] = []

# Study details
var study_events: Array[Dictionary] # Array[Dictionary[String, float]], where its like {"Event_String": time_float}

const VGLC_MAPPINGS: Dictionary[String, String] = {
	"X" : "Ground",
	"S" : "Block",
	"-" : "", # Air
	"?" : "Question",
	"Q" : "Question", # TODO: Change whats in the question block
	"E" : "Goomba",
	"<" : "Pipe",
	">" : "", # We ignore right side of pipes because our pipes are multi-tile
	"[" : "PipeBody",
	"]" : "", # Same thing as above but for pipe body
	"o" : "Coin",
	"B" : "CannonTop", # Not a real object, we do processing
	"b" : "CannonBody",
	"x" : "" # Player Path, ignore
}
# VGLC processed above ^ below is multi-layer stuff v
const VGLC_LAYER_MAPPINGS: Dictionary[String, String] = {
	"x" : "", # This is for player paths, we can ignore this
	"-" : "", # Air
	"|": "FlagPole", # Not a real object, we do processing
	"g": "Goomba",
	"?": "Question",
	"B": "Block",
	"M": "Question", # TODO: Change whats in the question block
	"#": "Ground",
	"+": "", # TODO: Invisible 1up block
	"[": "Pipe",
	"]": "", # We ignore right side of pipes because our pipes are multi-tile
	"O": "Block", # TODO: Coin brick
	"*": "Block", # TODO: Star brick
	"p": "PipeBody",
	"P": "", # Same thing as above but for pipe body
	"k": "Koopa",
	"H": "Block", # TODO (maybe): Beanstalk brick
	"V": "Plant",
	"K": "Koopa", # TODO: Parakoopa
	"Y": "", # TODO (maybe): Spring top
	"y": "", # Spring bottom
	"h": "", # TODO: Hammer Bros
	"o": "Coin",
	"l": "Lakitu",
	"C": "CannonTop", # Not a real object, we do processing
	"c": "CannonBody",
	"t": "Hard Shell",
	">": "Bar", # TODO: Left-right direction specified
	"d": "Stair", # TODO: Upside down pipes, for Lost  Levels
	"D": "Stair",
	"{": "Stair",
	"}": "Stair", # All upside down pipe data
	"X": "Plant", # TODO: Upside down plant, for Lost Levels
	"v": "Bar" # TODO: Up-down direction specified
}

var scene_info_cache: Dictionary # Dictionary[PackedScene, {size: Vector2i, name: StringName}]
var select_pos: Vector2i: # the grid position you have selected
	set(value):
		select_pos = Vector2i(
				clamp(value.x, 0, grid_size.x - 1),
				clamp(value.y, 0, grid_size.y - 1)
		)
		# You may be asking: Why don't we just use the occupied grid directly always?
		# Well, we probably could do something efficient that doesn't check for collisions at all,
		# but we need to differentiate between FG and BG anyways, so I use this approach
		var selecting_fg: bool = false # Whether we're selecting a foreground block
		var is_selecting: bool = false # Whether we're selecting anything at all
		if Game.selected_tile and Game.selected_tile.tile:
			selecting_fg = Game.selected_tile.fg
			is_selecting = true
		if not cursor_collider.get_overlapping_areas().is_empty() and (selecting_fg or not is_selecting):
			# Ideally this would only run whenever the select_pos actually changes, to simplify computation
			# However when you move the mouse really fast sometimes this isn't reliable
			var object_area: Area2D = cursor_collider.get_overlapping_areas()[0]
			var object_rect: Rect2 = object_area.shape_owner_get_owner(0).shape.get_rect()
			select_rect = Rect2i(round(object_area.global_position.x / scale.x + object_rect.position.x),
				round(object_area.global_position.y / scale.y + object_rect.position.y),
				round(object_rect.size.x), round(object_rect.size.y))
			var object: Tile = object_area.get_parent()
			# Always FG since we're just checking areas right now, so scenes
			selected_object = occupied_fg_grid[select_pos.x][select_pos.y]
		else:
			# We're selecting something on the map, but it's always 1x1 since it's a tile, so get the tile at that pos
			if not cursor_collider.get_overlapping_bodies().is_empty():
				var holding_bg: bool = is_selecting and not selecting_fg
				var layer: StringName = &"BG" if holding_bg else &"FG"
				var tile: TileData = (bg_layer if holding_bg else fg_layer).get_cell_tile_data(select_pos)
				if not tile:
					layer = &"FG" if holding_bg else &"BG"
					tile = (fg_layer if holding_bg else bg_layer).get_cell_tile_data(select_pos)
				if tile:
					if layer == &"FG":
						if is_selecting and !selecting_fg: selected_object = -1
						else: selected_object = occupied_fg_grid[select_pos.x][select_pos.y]
					else:
						if is_selecting and selecting_fg: selected_object = -1
						else: selected_object = occupied_bg_grid[select_pos.x][select_pos.y]
			else:
				selected_object = -1 # Nothing is selected
			if selected_object == -1 or objects_list[selected_object].is_empty() or not Game.object_sizes.has(objects_list[selected_object].name):
				if Game.selected_tile and Game.selected_tile.tile != "":
					var selected_tile_size: Vector2i = Game.object_sizes[Game.selected_tile.tile]
					select_rect = Rect2i(select_pos.x * tile_size as int,
							select_pos.y * tile_size as int + tile_size,
							selected_tile_size.x * tile_size as int,
							-selected_tile_size.y * tile_size as int)
				else:
					select_rect = Rect2i(select_pos.x * tile_size as int,
						select_pos.y * tile_size as int,
						tile_size as int,
						tile_size as int)
			else:
				var object: Dictionary = objects_list[selected_object]
				var object_size: Vector2i = Game.object_sizes[object.name]
				select_rect = Rect2i(object.coords.x * tile_size,
						(object.coords.y - object_size.y + 1) * tile_size,
						object_size.x * tile_size,
						object_size.y * tile_size)
			
		selection_highlight.queue_redraw()
			
var selected_object: int = -1 # index of object from the objects list we have selected right now
var select_rect: Rect2i # the shape that the object is

func _ready() -> void:
	Game.tile_size = tile_size
	Game.grid_size = grid_size
	shadow_viewport.world_2d = get_viewport().world_2d
	shadow_rect.material.set_shader_parameter("caster_texture", shadow_viewport.get_texture())
	RenderingServer.frame_pre_draw.connect(_sync_shadow_transform)
	RenderingServer.frame_pre_draw.connect(_sync_cursor)
	generate_map()
	Game.receive_suggestion.connect(_on_receive_suggestion)
	Game.receive_removal.connect(_on_receive_removal)
	Game.receive_camera.connect(_on_receive_camera)
	Game.end_turn.connect(_on_end_turn_button_pressed)
	Game.clear.connect(clear)
	Game.receive_selection.connect(finish_selection)
	Game.receive_clear_selections.connect(clear_selections)
	Game.receive_resize.connect(_on_receive_resize)
	Game.player_turn.connect(_on_player_turn)
	start_popup.popup_window = false
	start_popup.exclusive = true
	start_popup.popup_centered.call_deferred()

func _physics_process(_delta: float) -> void:
	# Highlight the tile / semantic object you're selecting
	var mouse: Vector2 = get_global_mouse_position()
	select_pos = floor(mouse / tile_size / scale)
	
func _process(delta: float) -> void:
	var max_x: float = get_viewport().get_visible_rect().size.x
	var ratio: float = get_viewport().get_mouse_position().x / max_x
	if not thinking and (get_viewport().get_mouse_position().y == clamp(get_viewport().get_mouse_position().y, 0, get_viewport().get_visible_rect().size.y)):
		if ratio > camera.drag_right_margin:
			var ratio_above: float = clamp(1 - (1.0 - ratio) * (1 / (1 - camera.drag_right_margin)), 0, 1)
			if ratio_above >= 1: ratio_above = 2 # double move speed at max
			camera.move_local_x(camera_move_speed * delta * ratio_above)
		if ratio < 1 - camera.drag_left_margin:
			var ratio_below: float = clamp(1 - (ratio * (1 / (1 - camera.drag_left_margin))), 0, 1)
			if ratio_below >= 1: ratio_below = 2 # double move speed at max
			camera.move_local_x(-camera_move_speed * delta * ratio_below)
		var max_camera_x := maxf((camera.limit_right - camera.get_viewport_rect().size.x) / scale.x, camera.limit_left) # so max can't be smaller than min
		camera.position = clamp(camera.position, Vector2(camera.limit_left, camera.limit_top), Vector2(max_camera_x, 0))

	camera_selection_sprite.queue_redraw()
	camera_selection_sprite.position = ((camera.get_screen_center_position() - camera.get_viewport_rect().size * 0.5) - Vector2(tile_size * 3, tile_size *  0.5)) / (scale * 2)

	if selecting:
		var mouse: Vector2 = floor(get_global_mouse_position() / scale / tile_size)
		if mouse.x * tile_size < selection_start.x:
			selection_end.x = floor(mouse.x * tile_size - selection_start.x - tile_size)
		else:
			selection_end.x = floor((mouse.x + 1) * tile_size - selection_start.x)
		if mouse.y * tile_size < selection_start.y:
			selection_end.y = floor(mouse.y * tile_size - selection_start.y - tile_size)
		else:
			selection_end.y = floor((mouse.y + 1) * tile_size - selection_start.y)
		selecting_box.queue_redraw()

func _on_run_button_pressed() -> void:
	# TODO: run simulator
	pass

func _on_save_button_pressed() -> void:
	save_file.show()

func _on_save_file_file_selected(path: String) -> void:
	save_level(path)

func _on_load_button_pressed() -> void:
	load_file.show()

func _on_open_file_file_selected(path: String) -> void:
	var file: FileAccess = FileAccess.open(path, FileAccess.READ)
	var contents: String = file.get_as_text()
	var rows : PackedStringArray =  contents.replace("\r", "").strip_edges().split("\n")
	if path.get_extension() == "csv":
		var size: PackedStringArray = file.get_csv_line()
		if size.size() != 2: return # Not a size
		clear()
		level_resize(size[0].to_int(), size[1].to_int())
		while file.get_position() < file.get_length():
			var object: PackedStringArray = file.get_csv_line()
			if object.size() != 5: return # Not an object
			place_object(object[0], Vector2i(object[1].to_int(), size[1].to_int() - 1 - object[2].to_int()))
	else:
		# VGLC data
		if rows.size() < 1: return
		if rows[0].length() < 1: return
		clear()
		level_resize(rows[0].length(), rows.size() + 1)
		var level_grid: Array[Array]
		level_grid.resize(rows[0].length())
		for y in level_grid:
			y.resize(rows.size() + 1)
		var mappings: Dictionary[String, String] = VGLC_MAPPINGS
		for row in rows:
			for x in row:
				if not VGLC_MAPPINGS.has(x):
					mappings = VGLC_LAYER_MAPPINGS
					break
		
		for y in rows.size():
			for x in rows[y].length():
				var tile: String = rows[y][x]
				level_grid[x][y] = mappings[tile]
				
		for x: int in level_grid.size():
			for y: int in level_grid[x].size():
				var og_object: String
				var og_below: String
				if y == level_grid[x].size() - 1:
					og_object = mappings["-"]
					og_below = og_object
					var real_bottom: String = mappings[rows[y-1][x]]
					if real_bottom == "Ground" or real_bottom == "Pipe" or real_bottom == "PipeBody":
						og_object = real_bottom
					level_grid[x][y] = og_object
				elif y == level_grid[x].size() - 2:
					og_object = mappings[rows[y][x]]
					og_below = mappings["-"]
					if og_object == "Ground":
						og_below = "Ground"
					elif og_object == "Pipe":
						og_below = "PipeBody"
				else:
					og_object = mappings[rows[y][x]]
					if og_object == "Ground" and mappings[rows[y - 1][x]] != "FlagPole": # Flag base is ground
						og_object = "Stair"
						level_grid[x][y] = "Stair"
					og_below = mappings[rows[y+1][x]]
					if y < level_grid[x].size() - 3:
						if og_below == "Ground":
							og_below = "Stair"
				
				if og_object == "Pipe" and og_below == "PipeBody":
					# Pipes are originated in the bottom left and are 2x2, so the PipeBody below should really just be Pipe
					# Keep in mind that the right side of pipes is bound to "" so we only need to do this check
					level_grid[x][y] = ""
					level_grid[x][y+1] = "Pipe"
				if og_object == "CannonTop":
					# Cannons are 1x2 or 1x1 so we need to figure out which they are here
					if y == level_grid[x].size() - 1:
						level_grid[x][y] = "SmallCannon"
						continue
					if og_below != "CannonBody":
						level_grid[x][y] = "SmallCannon"
						continue
					else:
						level_grid[x][y] = ""
						level_grid[x][y+1] = "Cannon"
				if og_object == "FlagPole":
					level_grid[x][y] = ""
					if og_below != "FlagPole":
						level_grid[x][y+1] = "Flag"
				if og_object == "Bar":
					# We go top to bottom, left to right, so we can just delete the guy to the right
					level_grid[x + 1][y] = ""
						
		for x in level_grid.size():
			for y in level_grid[x].size():
				var object: String = level_grid[x][y]
				if object and object != "":
					place_object(level_grid[x][y], Vector2i(x, y)) # VGLC levels don't represent the bottom tile for some reason

func _on_clear_button_pressed() -> void:
	clear()

func _on_remove_button_pressed() -> void:
	for suggest: Dictionary in Game.last_suggestion:
		var object: Dictionary = objects_list[suggest.object_index]
		if object:
			if object.name == suggest.name and object.coords == suggest.coords:
				delete_object(suggest.object_index)

func _on_end_button_pressed() -> void:
	name_popup.show()

func _on_file_save_button_pressed() -> void:
	if save_level("res://Levels/%s.csv" % file_name.text):
		study_add("Study End")
		save_log("res://Logs/%s.txt" % file_name.text)
		name_popup.hide()
		get_tree().quit()

func _on_selection_toggled(toggled_on: bool) -> void:
	preference_selecting = toggled_on
	
func _input(event: InputEvent) -> void:
	if thinking: return
	if event is InputEventMouseButton or event is InputEventMouseMotion:
		if not preference_selecting:
			if event.button_mask == MOUSE_BUTTON_LEFT:
				if selected_object != -1 or not Game.selected_tile or not Game.selected_tile.tile:
					if Game.selected_tile != null:
						highlight_error()
					return
				place_object(Game.selected_tile.tile, select_pos, Game.selected_tile.fg, true)
				
			elif event.button_mask == MOUSE_BUTTON_RIGHT:
				# Try to delete from either layer, but if theres an overlap prioritize the layer youre holding
				var target: int = selected_object
				# Clicks will delete both but dragging only deletes yours to prevent accidental double deletions
				if target == -1 and event is InputEventMouseButton:
					target = maxi(occupied_fg_grid[select_pos.x][select_pos.y], occupied_bg_grid[select_pos.x][select_pos.y])
				delete_object(target)
		else:
			if event is InputEventMouseButton:
				if event.button_index != MOUSE_BUTTON_LEFT and event.button_index != MOUSE_BUTTON_RIGHT: return
				selecting = false
				if not event.is_pressed():
					var rect: Rect2i = make_selection_rect(selection_start, selection_end)
					finish_selection(Rect2i(rect.position / tile_size, rect.size / tile_size), selection_positive)
			if not event.is_pressed():
				return
			if not selecting:
				selecting = true
				selection_positive = event.button_mask == MOUSE_BUTTON_LEFT
				selection_start = floor((get_global_mouse_position()/scale) / tile_size) * tile_size
	
func _sync_cursor() -> void:
	cursor_collider.position = get_global_mouse_position() / scale
			
func _sync_shadow_transform() -> void:
	var vp: Viewport = get_viewport()
	var target_size: Vector2i = Vector2i(vp.get_visible_rect().size)
	if shadow_viewport.size != target_size:
		shadow_viewport.size = target_size
	shadow_viewport.canvas_transform = vp.canvas_transform

func _on_grid_draw() -> void:
	var lines := PackedVector2Array()
	for y in range(grid_size.y):
		lines.append(Vector2(0, y * tile_size))
		lines.append(Vector2(grid_size.x * tile_size, y * tile_size))
	for x in range(grid_size.x):
		lines.append(Vector2(x * tile_size, 0))
		lines.append(Vector2(x * tile_size, grid_size.y * tile_size))

	grid.draw_multiline(lines, Color.BLACK, 1.5)

func _on_camera_selection_sprite_draw() -> void:
	camera_selection_sprite.draw_rect(Rect2(camera_selection_sprite.position, camera_selection_sprite.texture.get_size()), Color.WHITE, false, tile_size)

func _on_end_turn_button_pressed() -> void:
	Game.send_state(objects_list, occupied_fg_grid, occupied_bg_grid, selections, round(camera.position.x / tile_size))
	# Reset selection every turn, it gets saved into python regardless
	study_add("Ended Turn")
	clear_selections()
	thinking_panel.show()
	thinking = true

func _on_selection_highlight_draw() -> void:
	selection_highlight.draw_rect(select_rect, Color.WHITE, true)

func _on_selecting_box_draw() -> void:
	if selecting:
		selecting_box.draw_rect(make_selection_rect(selection_start, selection_end), Color.GREEN if selection_positive else Color.RED, false, 3)
	for current_selection in selections:
		selecting_box.draw_rect(current_selection.selection, Color.GREEN if current_selection.positive else Color.RED, false, 3)
		selecting_box.draw_rect(current_selection.selection, Color(Color.GREEN if current_selection.positive else Color.RED, 0.5), true)
		
	# Highlight most recent AI suggestions
	var cells: Dictionary[Vector2i, bool] = {}
	for suggest: Dictionary in Game.last_suggestion:
		var _grid: Array[Array] = occupied_fg_grid if Game.fg_objects.has(suggest.name) else occupied_bg_grid
		var index = _grid[suggest.coords.x][suggest.coords.y]
		if index == -1:
			continue
		var object: Dictionary = objects_list[index]
		if object.is_empty() or object.name != suggest.name or object.coords != suggest.coords:
			# The AI suggestion isn't valid anymore
			continue
		var size: Vector2i = Game.object_sizes[object.name]
		for x in size.x:
			for y in size.y:
				cells[Vector2i(object.coords.x + x, object.coords.y - y)] = true
				
	var width: float = 2.0
	var half_width: float = width / 2.0
	var lines: PackedVector2Array = PackedVector2Array()
	for cell: Vector2i in cells:
		var top_left: Vector2 = Vector2(cell * tile_size)
		var top_right: Vector2 = top_left + Vector2(tile_size, 0)
		var bottom_left: Vector2 = top_left + Vector2(0, tile_size)
		var bottom_right: Vector2 = top_left + Vector2(tile_size, tile_size)
		selecting_box.draw_rect(Rect2(top_left, Vector2(tile_size, tile_size)), Color(ai_suggestion_colour, 0.25), true)
		if not cells.has(cell + Vector2i.UP):
			lines.append_array([top_left - Vector2(half_width, 0), top_right + Vector2(half_width, 0)])
		if not cells.has(cell + Vector2i.DOWN):
			lines.append_array([bottom_left - Vector2(half_width, 0), bottom_right + Vector2(half_width, 0)])
		if not cells.has(cell + Vector2i.LEFT):
			lines.append_array([top_left - Vector2(0, half_width), bottom_left + Vector2(0, half_width)])
		if not cells.has(cell + Vector2i.RIGHT):
			lines.append_array([top_right - Vector2(0, half_width), bottom_right + Vector2(0, half_width)])
		if not lines.is_empty():
			selecting_box.draw_multiline(lines, ai_suggestion_colour, width)

func _on_start_button_pressed() -> void:
	start_popup.hide()
	study_events = []
	study_add("Study Start")
	clear()

func _on_study_timer_timeout() -> void:
	timer_seconds += 1

func _on_receive_suggestion(tile: StringName, coords: Vector2i):
	pending_suggestions.append({"name": tile, "coords": coords})

func _on_receive_removal(tile: StringName, coords: Vector2i):
	delete_object(objects_list.find_custom(func(object): return not object.is_empty() and object.name == tile and object.coords == coords))

func _on_receive_camera(x: int):
	camera.position.x = x * tile_size

func _on_player_turn():
	thinking_panel.hide()
	var view_width: float = get_viewport().get_visible_rect().size.x / scale.x
	for suggest in pending_suggestions:
		camera.position.x = suggest.coords.x * tile_size - view_width / 2  # _process clamps it
		if place_object(suggest.name, suggest.coords):
			Game.last_suggestion.append({"name": suggest.name, "coords": suggest.coords, "object_index": last_object_index})
			selecting_box.queue_redraw()
		await get_tree().create_timer(ai_delay).timeout
	pending_suggestions.clear()
	thinking = false
	study_add("Player Turn")
	selecting_box.queue_redraw()

func clear_selections() -> void:
	selections = []
	selecting_box.queue_redraw()

func finish_selection(rect: Rect2i, positive: bool, guess: bool = false) -> void:
	# TODO: Make this UX better. Make confirming selections be a button that locks in what's currently selected
	# Grow selection so we don't have anything partial in the selection
	var grown: bool = true
	while grown:
		grown = false
		for x in range(rect.position.x, rect.end.x):
			for y in range(rect.position.y, rect.end.y):
				if x < 0 or x >= grid_size.x or y < 0 or y >= grid_size.y: continue
				for index in [occupied_fg_grid[x][y], occupied_bg_grid[x][y]]:
					if index == -1: continue
					var object: Dictionary = objects_list[index]
					var object_size: Vector2i = Game.object_sizes[object.name]
					var object_rect: Rect2i = Rect2i(object.coords.x, object.coords.y - object_size.y + 1, object_size.x, object_size.y)
					if not rect.encloses(object_rect):
						rect = rect.merge(object_rect)
						grown = true

	# Cache selection
	var indexes: Array[int]
	var objects: Array[Dictionary]
	var empty: Array[Vector2i]
	for x in range(rect.position.x, rect.end.x):
		for y in range(rect.position.y, rect.end.y):
			if x < 0 or x >= grid_size.x or y < 0 or y >= grid_size.y: continue
			for index in [occupied_fg_grid[x][y], occupied_bg_grid[x][y]]:
				if index != -1 and not indexes.has(index):
					indexes.append(index)
					objects.append(objects_list[index].duplicate())
			if occupied_fg_grid[x][y] == -1 and occupied_bg_grid[x][y] == -1:
				empty.append(Vector2i(x, y))

	selections.append({&"selection": Rect2i(rect.position * tile_size, rect.size * tile_size), &"positive": positive, &"guess": guess, &"objects": objects, &"empty": empty})
	study_add("%s Selection at %d, %d with size %d, %d" % ["Positive" if positive else "Negative", rect.position.x, grid_size.y - 1 - rect.position.y, rect.size.x, rect.size.y])
	selecting_box.queue_redraw()

func make_selection_rect(_selection_start: Vector2i, _selection_end: Vector2i) -> Rect2i:
	var offset: Vector2i = Vector2i(tile_size if _selection_end.x < 0 else 0, tile_size if _selection_end.y < 0 else 0)
	return Rect2i(_selection_start + offset, _selection_end).abs()


func highlight_error():
	if error_cooldown.time_left == 0:
		error_highlight.play("error")
		error_cooldown.start()

func place_object(tile: StringName, pos: Vector2i, fg = null, user: bool = false) -> bool:
	if fg == null: fg = Game.fg_objects.has(tile)
	
	var selected_size: Vector2i = Game.object_sizes[tile]
	var occupied_grid: Array[Array] = occupied_fg_grid if fg else occupied_bg_grid
	var layer: TileMapLayer = fg_layer if fg else bg_layer
	var fill_grid: Array[Vector2i]
	for x in selected_size.x:
		for y in selected_size.y:
			fill_grid.append(Vector2i(pos.x + x, pos.y - y))
			if pos.x + x >= occupied_grid.size() or pos.y - y < 0 or occupied_grid[pos.x + x][pos.y - y] != -1:
				# Can't place either out of bounds or on something that already exists
				if user:
					highlight_error()
				else:
					print("Object failed to place!")
					push_error("RL sent incorrect tile: " + tile + " at " + str(pos))
				return false
	
	# Okay, it's a valid placement position, you got me
	var index: int
	# WARNING: If this ends up fucking up the model, REMOVE THIS
	# We are recycling deleted indexes. This might be a bad thing for learning, actually!
	if not deleted_objects.is_empty():
		deleted_objects.sort()
		index = deleted_objects.pop_front()
	else:
		index = objects_list.size()
		objects_list.append({})
		
	last_object_index = index
	
	objects_list[index] = new_object(tile, pos, &"FG" if fg else &"BG")
	
	for cell: Vector2i in fill_grid:
		occupied_grid[cell.x][cell.y] = index
	
	# If it's a scene, we can just place it because it's already initialized bottom left
	# If it's not a scene, then we need to adjust its origin to account for the pattern being originated top right
	layer.set_pattern(pos - Vector2i(0, (selected_size.y - 1) if not Game.rl_name_scene[tile] else 0),
			Game.rl_name_to_placeable[tile])
	
	if user:
		Game.turn_actions.append({"name": tile, "coords": [pos.x, grid_size.y - 1 - pos.y]})
		error_cooldown.start() # To make dragging tiles not error
		error_highlight.play("RESET")
	print("Placed %s at %d,%d" % [tile, pos.x, pos.y])
	study_add("Added %s at %d, %d" % [tile, pos.x, grid_size.y - 1 - pos.y])
	selecting_box.queue_redraw()
	return true

# We don't need to -1 to our coords because the boundaries technically start at -1!
func new_object(_name: StringName, coords: Vector2i, layer: StringName) -> Dictionary:
	return {&"name": _name, &"coords": coords, &"layer": layer}

func delete_object(object_index: int) -> void:
	if object_index == -1: return # trying to delete an empty tile!
	if objects_list[object_index].is_empty(): return # already deleted!
	var layer_name: StringName = objects_list[object_index].layer
	var deleted_object = objects_list[object_index].duplicate()
	objects_list[object_index] = {}
	var occupied_grid: Array[Array]
	var layer: TileMapLayer
	if layer_name == &"FG":
		occupied_grid = occupied_fg_grid
		layer = fg_layer
	else:
		occupied_grid = occupied_bg_grid
		layer = bg_layer
	
	var delete_coords: Array[Vector2i]
	
	for x: int in occupied_grid.size():
		for y: int in occupied_grid[x].size():
			if occupied_grid[x][y] == object_index:
				occupied_grid[x][y] = -1
				delete_coords.append(Vector2i(x, y))
				
	for coords: Vector2i in delete_coords:
		layer.set_cell(coords) # delete the tile at this cell

	print("Deleted %s at %d,%d" % [deleted_object.name, deleted_object.coords.x, deleted_object.coords.y])
	study_add("Remove %s at %d, %d" % [deleted_object.name, deleted_object.coords.x, grid_size.y - 1 - deleted_object.coords.y])
	deleted_objects.append(object_index)
	selecting_box.queue_redraw()
	
func clear() -> void:
	for object: int in objects_list.size():
		delete_object(object)
	
	objects_list = []
	deleted_objects = []
	Game.last_suggestion = []
	study_add("Grid Cleared")

func generate_map() -> void:
	# This would be better as a Resource, of course, but I'm doing it as a Dictionary for easier JSONifying to send to python
	# By the way, all tiles originate in bottom left as 0,0, and y rises as it goes up
	# This is because there are some tiles that have blank tiles in the top left
	# So I want the origin of everything to be bottom left
	
	occupied_fg_grid.resize(grid_size.x as int) # Ignore boundaries
	occupied_bg_grid.resize(grid_size.x as int)
	for x in occupied_fg_grid:
		x.resize(grid_size.y as int)
	for x in occupied_bg_grid:
		x.resize(grid_size.y as int)
		
	var add_to_grid: Callable = func(_grid: Array[Array], coords: Vector2i, index: int) -> void:
		_grid[coords.x][coords.y] = index
		
	var find_and_add_tile: Callable = func(coords: Vector2i, fg: bool) -> void:
		var occupied_grid: Array[Array]
		var layer_name: StringName
		var layer: TileMapLayer
		if fg:
			occupied_grid = occupied_fg_grid
			layer_name = &"FG"
			layer = fg_layer
		else:
			occupied_grid = occupied_bg_grid
			layer_name = &"BG"
			layer = bg_layer
			
		if occupied_grid[coords.x][coords.y] != null: return # If it's already occupied, we can skip adding this tile
		# This is relevant for a few niche cases, mostly for things like the water which occupies 2 spaces
			
		var add_multitile: Callable = func(new_coords: Vector2i, _name: StringName, atlas_coords: Vector2i, index: int, self_function: Callable) -> void:
			var tile: TileData = layer.get_cell_tile_data(new_coords)
			if !tile: return
			var tile_name: StringName = tile.get_custom_data("RLName")
			if !tile_name.split("&").has(_name): return
			var objects: Dictionary[StringName, Vector2i]
			objects.assign(tile.get_custom_data("RLObjects"))
			if objects.is_empty(): return
			if !objects.has(_name): return
			if objects[_name] != atlas_coords: return
			occupied_grid[new_coords.x][new_coords.y] = index
			
			# Since we always originate from the bottom left, we can always flood right and up
			if new_coords.x + 1 < occupied_grid.size():
				self_function.call(new_coords + Vector2i(1, 0), _name, atlas_coords + Vector2i(1, 0), index, self_function) # Right
			if new_coords.y - 1 >= 0:
				self_function.call(new_coords - Vector2i(0, 1), _name, atlas_coords + Vector2i(0, 1), index, self_function) # Up, remember that atlas coords are y up positive
		
		var source_id: int = layer.get_cell_source_id(coords)
		if source_id != -1:
			var source: TileSetSource = layer.tile_set.get_source(source_id)
			if source is TileSetAtlasSource:
				var tile: TileData = layer.get_cell_tile_data(coords)
				if tile and !tile.get_custom_data("Boundary"): # Only tiles that are part of the game
					var tile_name: StringName = tile.get_custom_data("RLName")
					if tile_name != "": # If the tile is supported by RL
						var objects: Dictionary[StringName, Vector2i]
						objects.assign(tile.get_custom_data("RLObjects"))
						if objects.is_empty():
							add_to_grid.call(occupied_grid, coords, objects_list.size())
							objects_list.append(new_object(tile_name, coords, layer_name))
						else:
							var object_name: StringName = tile_name # In the 1-size case, the object is always the same as the tile name.
							if objects.size() != 1:
								# in the case where there are two possible objects, figure out which one is appropriate by looking up
								# this works because all duplicate objects share a 0,0
								var above_tile: TileData = layer.get_cell_tile_data(coords - Vector2i(0, 1))
								if !above_tile:
									print("ERROR: " + object_name + " was somehow cut off at the top at coords %s!" % coords)
									return
								for check_name: StringName in objects.keys():
									var above_tile_name: StringName = above_tile.get_custom_data("RLName")
									if !above_tile_name: continue
									if !above_tile_name.split("&").has(check_name): continue
									object_name = check_name # We found it, an object that's vertically contiguous!
									break
							if !objects.has(object_name): 
								print("ERROR: " + object_name + " was somehow attempted to be checked")
								return
							if objects[object_name] != Vector2i.ZERO: return # We only originate from 0,0
							add_multitile.call(coords, object_name, Vector2i.ZERO, objects_list.size(), add_multitile)
							
							if tile.get_custom_data("Loops"):
								if tile.get_custom_data("Loops").x > 0:
									for i in tile.get_custom_data("Loops").x:
										add_multitile.call(coords + Vector2i(i + 1, 0), object_name, Vector2i.ZERO, objects_list.size(), add_multitile)
								if tile.get_custom_data("Loops").y > 0:
									for i in tile.get_custom_data("Loops").y:
										add_multitile.call(coords - Vector2i(0, i + 1), object_name, Vector2i.ZERO, objects_list.size(), add_multitile)
								
							objects_list.append(new_object(object_name, coords, layer_name))
			elif source is TileSetScenesCollectionSource:
				var info: Dictionary = get_scene_info(source, layer.get_cell_alternative_tile(coords))
				if !info.name: return # Delete anything that we haven't given an RL name, because it's not in our database
				for x in info.size.x:
					for y in info.size.y:
						add_to_grid.call(occupied_grid, coords + Vector2i(x, -y), objects_list.size())
				objects_list.append(new_object(info.name, coords, layer_name))
				
	# -2 here because of the boundaries; one in the negatives, one positive + 1
	for x in grid_size.x:
		for y in grid_size.y:
			var coords := Vector2i(x as int, y as int)
			
			find_and_add_tile.call(coords, true)
			find_and_add_tile.call(coords, false)
			
	# replace nulls with -1
	for x in occupied_bg_grid.size():
		for y in occupied_bg_grid[x].size():
			if occupied_bg_grid[x][y] == null:
				occupied_bg_grid[x][y] = -1
			if occupied_fg_grid[x][y] == null:
				occupied_fg_grid[x][y] = -1
				
	# temporary for debugging, for some reason pads a couple extra rows, idk
	var rotated_grid: Array = range(occupied_bg_grid[0].size()).map(func(col): return occupied_bg_grid.map(func(row): return row[col]))
	for x in rotated_grid:
		var row = x
		for y in row.size():
			row[y] = "%3d" % row[y]
		print(row)

func get_scene_info(source: TileSetScenesCollectionSource, scene_id: int) -> Dictionary:
	var tile_scene: PackedScene = source.get_scene_tile_scene(scene_id)
	if scene_info_cache.has(tile_scene):
		return scene_info_cache[tile_scene]
	var tile: Tile = tile_scene.instantiate()
	var rl_name: StringName = tile.rl_name
	var size: Vector2i = tile.get_size(tile_size)
	tile.free()
	scene_info_cache[tile_scene] = {"name": rl_name, "size": size}
	return scene_info_cache[tile_scene]

func save_log(directory: String) -> bool: # true if succeeds, false if fails
	if directory.is_empty() or directory == "res://Logs/.txt": return false
	var log_string: String = ""
	for i in len(study_events):
		var event_string = study_events[i].keys()[0]
		var event_time = study_events[i].values()[0]
		log_string += "%s:  time = %f\n" % [event_string, event_time]
	var file: FileAccess = FileAccess.open(unused_path(directory), FileAccess.WRITE)
	file.store_string(log_string)
	return true

func save_level(directory: String) -> bool: # true if succeeds, false if fails
	if directory.is_empty() or directory == "res://Levels/.csv": return false
	var objects_csv_string: String
	objects_csv_string = "%d,%d" % [grid_size.x, grid_size.y]
	for object:Dictionary in objects_list:
		if object.is_empty(): continue
		var obj_string: String
		var obj_size: Vector2i = Game.object_sizes[object.name]
		obj_string = "\n%s,%d,%d,%d,%d" % [object.name, object.coords.x, grid_size.y - 1 - object.coords.y, obj_size.x, obj_size.y]
		objects_csv_string += obj_string
	var file: FileAccess = FileAccess.open(unused_path(directory), FileAccess.WRITE)
	file.store_string(objects_csv_string)
	return true

func unused_path(path: String) -> String: # Append a number if the file already exists to prevent overwrites
	var base: String = path.get_basename() 
	var extension: String = path.get_extension()
	var number: int = 1
	while FileAccess.file_exists(path):
		path = "%s_%d.%s" % [base, number, extension]
		number += 1
	return path

func level_resize(width: int, _height: int):
	# Currently this only actually supports width changes, mostly because height changes would require changing the interface
	width = maxi(width, MIN_WIDTH)
	
	var old_width: int = grid_size.x
	if width == old_width: return
	
	for x in range(width, old_width):
		for y in grid_size.y:
			# go through the occupied grid to do this so we can grab things that are only partly in the end even if their origin isnt there
			delete_object(occupied_fg_grid[x][y])
			delete_object(occupied_bg_grid[x][y])

	var _boundary_cells: Callable = func(x: int, rows: Rect2i) -> Array[Dictionary]:
		var cells: Array[Dictionary] = []
		for y in range(rows.position.y, rows.end.y):
			var coords := Vector2i(x, y)
			var data := fg_layer.get_cell_tile_data(coords)
			if data and data.get_custom_data("Boundary"):
				cells.append({"y": y, "source": fg_layer.get_cell_source_id(coords),
					"atlas": fg_layer.get_cell_atlas_coords(coords), "alt": fg_layer.get_cell_alternative_tile(coords)})
		return cells
			
	# reposition the boundary wall
	var rows: Rect2i = fg_layer.get_used_rect()
	var wall: Array[Dictionary] = _boundary_cells.call(old_width, rows)
	var filler: Array[Dictionary] = _boundary_cells.call(old_width - 1, rows)
	for x in range(mini(old_width, width), old_width + 1):
		for y in range(rows.position.y, rows.end.y):
			fg_layer.erase_cell(Vector2i(x, y))
	for x in range(old_width, width):
		for cell in filler:
			fg_layer.set_cell(Vector2i(x, cell.y), cell.source, cell.atlas, cell.alt)
	for cell in wall:
		fg_layer.set_cell(Vector2i(width, cell.y), cell.source, cell.atlas, cell.alt)
	
	# resize occupied grids
	grid_size.x = width
	for occupied in [occupied_fg_grid, occupied_bg_grid]:
		occupied.resize(width)
		for x in range(old_width, width):
			var column: Array = []
			column.resize(grid_size.y)
			column.fill(-1)
			occupied[x] = column
			
	# misc
	camera.limit_right += int((width - old_width) * tile_size * scale.x)
	background.size.x += (width - old_width) * tile_size * scale.x / background.get_global_transform().get_scale().x
	Game.grid_size = grid_size
	clear_selections()
	grid.queue_redraw()
	level_resized.emit(width)
	
func _on_receive_resize(size: Vector2i) -> void:
	clear()
	level_resize(size.x, size.y)
	
func study_add(event: String) -> void:
	var study_event: Dictionary
	study_event[event] = time
	study_events.append(study_event)
