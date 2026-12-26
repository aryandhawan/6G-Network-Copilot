import threading
import time
from dataclasses import dataclass
from typing import Any
from metrics import radio_map_metrics,paths_metrics,to_numpy
from artifacts import build_artifact
import logging
import numpy as np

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
    power_dbm: float = 44.0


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
                    power_dbm=tx.power_dbm,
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
            try:
                rss = to_numpy(rm.rss)
                best_w = rss.max(axis=0)
                with np.errstate(divide="ignore"):
                    grid_dbm = 10 * np.log10(best_w * 1000)
                cc = to_numpy(rm.cell_centers) 
                print("cell_centers:", cc.shape, cc[0, 0, 1], cc[-1, 0, 1])                     # expected shape [cells_y, cells_x, 3]; print it once
                x_min = float(cc[0, 0, 0] - cell_size[0] / 2)
                y_min = float(cc[0, 0, 1] - cell_size[1] / 2)
                artifact_id = build_artifact(
                    grid_dbm, x_min, y_min, cell_size,
                    [(t.name, t.position[0], t.position[1]) for t in transmitters],
                    title=f"{scene_name}: best-server signal",
                )
                return {
                    "scene": scene_name, "tx_count": len(transmitters), "duration_ms": duration_ms,
                    **radio_map_metrics(rm.rss, threshold_db),
                    "artifact_id": artifact_id,
                }
            except Exception:
                logging.exception("heatmap generation failed")
                return {
                    "scene": scene_name, "tx_count": len(transmitters), "duration_ms": duration_ms,
                    **radio_map_metrics(rm.rss, threshold_db),
                    "artifact_id": None, "heatmap_error": "render failed",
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
    "scene": scene_name, "rx_pos": rx_pos, "duration_ms": duration_ms,
    **paths_metrics(paths.a, paths.tau, paths.interactions,
                    [t.name for t in transmitters]),
}

if __name__ == "__main__":
    engine = SionnaEngine()
    txs = [
        TxSpec("tx1", (0.0, 30.0, 10.0), power_dbm=44.0),
        TxSpec("tx2", (40.0, -30.0, 10.0), power_dbm=44.0),
    ]
    r = engine.run_radio_map("simple_street_canyon", txs, cell_size=(5.0, 5.0), threshold_db=-95.0)
    print(r)
    