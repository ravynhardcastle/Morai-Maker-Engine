extends Node2D

@export var tilemap: Node2D
@export var viewport: SubViewport
@export var camera: Camera2D
@onready var fg_layer:TileMapLayer = tilemap.layers[tilemap.layers.find_custom(func(layer): return layer.name == "ForegroundLayer")]

@onready var tile_size: int = fg_layer.tile_set.tile_size.x

var world_rect
var target_zoom

func _ready() -> void:
	viewport.get_viewport().world_2d = tilemap.get_viewport().world_2d
	tilemap.level_resized.connect(func(_w: int): refresh())
	refresh()
	
func refresh() -> void:
	var used: Rect2i = fg_layer.get_used_rect()
	# plus and minus one because we have a buffer layer of block blocks around
	world_rect = Rect2(Vector2(used.position + Vector2i.ONE) * tile_size,
			Vector2(used.size - Vector2i.ONE * 2) *  tile_size)
	var zoom: Vector2 = Vector2(viewport.size) / world_rect.size
	target_zoom = min(zoom.x, zoom.y) / 3
	camera.position = world_rect.get_center() * 3
	camera.zoom = Vector2(target_zoom, target_zoom)

func _unhandled_input(event: InputEvent) -> void:
	if (event is InputEventMouseButton or event is InputEventMouseMotion) and event.button_mask == MOUSE_BUTTON_LEFT:
		var map_ratio: float = event.position.x / viewport.size.x
		var map_distance: int = round(tilemap.camera.limit_right * map_ratio)
		var camera_size: Vector2 = tilemap.camera.get_viewport_rect().size
		tilemap.camera.position = Vector2((map_distance - camera_size.x/2) / tilemap.scale.x, 0)
