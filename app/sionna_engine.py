import threading
import time
from dataclasses import dataclass
from typing import Any

try:
    import sionna
    from sionna.rt import (
        PathSolver,
        PlanarArray,
        RadioMapSolver,
        Receiver,
        Transmitter,
        load_scene,
    )

    SCENE_MAP: dict[str, Any] = {
        "munich": sionna.rt.scene.munich,
        "etoile": sionna.rt.scene.etoile,
        "simple_street_canyon": sionna.rt.scene.simple_street_canyon,
    }
    SIONNA_AVAILABLE = True
except Exception:
    SCENE_MAP = {
        "munich": "munich",
        "etoile": "etoile",
        "simple_street_canyon": "simple_street_canyon",
    }
    SIONNA_AVAILABLE = False


@dataclass
class TxSpec:
    name: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float] = (0.0, 0.0, 0.0)


class SionnaEngine:
    def __init__(self) -> None:
        self._scenes: dict[str, Any] = {}
        self._lock = threading.Lock()

    def list_scenes(self) -> list[str]:
        return list(SCENE_MAP.keys())

    def get_scene(self, scene_name: str) -> Any:
        if scene_name not in SCENE_MAP:
            raise ValueError(f"Unsupported scene: {scene_name}")
        if not SIONNA_AVAILABLE:
            return scene_name
        if scene_name not in self._scenes:
            scene = load_scene(SCENE_MAP[scene_name])
            scene.tx_array = PlanarArray(
                num_rows=4,
                num_cols=2,
                vertical_spacing=0.7,
                horizontal_spacing=0.5,
                pattern="tr38901",
                polarization="VH",
            )
            scene.rx_array = PlanarArray(
                num_rows=1,
                num_cols=1,
                vertical_spacing=0.5,
                horizontal_spacing=0.5,
                pattern="dipole",
                polarization="cross",
            )
            self._scenes[scene_name] = scene
        return self._scenes[scene_name]

    def _reset_devices(self, scene: Any, transmitters: list[TxSpec]) -> None:
        for name in list(scene.transmitters.keys()):
            scene.remove(name)
        for name in list(scene.receivers.keys()):
            scene.remove(name)
        for tx in transmitters:
            scene.add(
                Transmitter(
                    name=tx.name,
                    position=tx.position,
                    orientation=tx.orientation,
                )
            )

    def run_radio_map(
        self,
        scene_name: str,
        transmitters: list[TxSpec],
        cell_size: tuple[float, float] = (5.0, 5.0),
        threshold_db: float = -95.0,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        with self._lock:
            scene = self.get_scene(scene_name)
            if not SIONNA_AVAILABLE:
                duration_ms = int((time.perf_counter() - start) * 1000)
                return {
                    "scene": scene_name,
                    "tx_count": len(transmitters),
                    "threshold_db": threshold_db,
                    "mock": True,
                    "duration_ms": duration_ms,
                    "metrics": {"dead_zone_pct": None, "median_db": None},
                }
            self._reset_devices(scene, transmitters)
            solver = RadioMapSolver()
            rm = solver(scene, cell_size=cell_size)
            duration_ms = int((time.perf_counter() - start) * 1000)
            return {
                "scene": scene_name,
                "tx_count": len(transmitters),
                "radio_map_type": type(rm).__name__,
                "threshold_db": threshold_db,
                "duration_ms": duration_ms,
            }

    def run_paths(
        self,
        scene_name: str,
        transmitters: list[TxSpec],
        rx_pos: tuple[float, float, float],
        max_depth: int = 3,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        with self._lock:
            scene = self.get_scene(scene_name)
            if not SIONNA_AVAILABLE:
                duration_ms = int((time.perf_counter() - start) * 1000)
                return {
                    "scene": scene_name,
                    "rx_pos": rx_pos,
                    "max_depth": max_depth,
                    "mock": True,
                    "duration_ms": duration_ms,
                }
            self._reset_devices(scene, transmitters)
            scene.add(
                Receiver(
                    name="probe_rx",
                    position=rx_pos,
                    orientation=(0.0, 0.0, 0.0),
                )
            )
            solver = PathSolver()
            paths = solver(scene, max_depth=max_depth)
            duration_ms = int((time.perf_counter() - start) * 1000)
            return {
                "scene": scene_name,
                "rx_pos": rx_pos,
                "paths_type": type(paths).__name__,
                "duration_ms": duration_ms,
            }

if __name__=="__main__":
    engine = SionnaEngine()
    print("Available scenes:", engine.list_scenes())
    scene_name = "simple_street_canyon"
    transmitters = [
        TxSpec(name="tx1", position=(0.0, 0.0, 10.0)),
        TxSpec(name="tx2", position=(50.0, 50.0, 10.0)),
    ]
    radio_map_result = engine.run_radio_map(scene_name, transmitters)
    print("Radio map result:", radio_map_result)
    rx_pos = (25.0, 25.0, 1.5)
    paths_result = engine.run_paths(scene_name, transmitters, rx_pos)
    print("Paths result:", paths_result)