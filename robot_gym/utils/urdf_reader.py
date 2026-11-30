"""Resolve a robot description and read movable joints in authored order."""

from pathlib import Path
import xml.etree.ElementTree as ET

from ressources import ROBOTS_DIR


class URDFReader:
    def __init__(self, robot_file_name: str):
        requested = Path(robot_file_name)
        self.robot_file_name = requested.name
        self.robot_file_format = requested.suffix.lower().lstrip(".")
        if self.robot_file_format not in ("urdf", "xml"):
            raise ValueError(f"Unsupported robot file format: {requested.suffix}. Expected .urdf or .xml.")

        if requested.is_absolute() or requested.parent != Path("."):
            path = requested.resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
        else:
            robots = Path(ROBOTS_DIR)
            matches = sorted(path for path in robots.rglob(requested.name) if path.is_file())
            if not matches:
                raise FileNotFoundError(f"Robot file '{requested}' not found under {robots}")
            if len(matches) != 1:
                raise ValueError(f"Ambiguous robot filename '{requested}': {matches}; supply an explicit path")
            path = matches[0].resolve()

        self.robot_file_path_absolute = path
        self.root = ET.parse(path).getroot()
        joints = self.root.findall(".//joint")
        self.joint_names = [joint.get("name") for joint in joints
                            if joint.get("type", "").lower() != "fixed" and joint.get("name")]

    def velocity_limits(self):
        """Read authored speed limits (rad/s for rotary joints) when the task supplies none."""
        limits = {}
        for joint in self.root.findall("joint"):
            limit = joint.find("limit")
            if limit is not None and limit.get("velocity") is not None:
                limits[joint.get("name")] = float(limit.get("velocity"))
        missing = [name for name in self.joint_names if name not in limits]
        if missing:
            raise ValueError(f"Set control.dof_vel_limits for joints without a URDF speed limit: {missing}")
        return limits
