#!/nsls2/conda/envs/2024-2.3-py311-tiled/bin/python

import sys
import time
import signal
import threading
import argparse

import numpy as np
import scipy.ndimage as ndi
from skimage import measure, segmentation
import algotom.util.calibration as calib
from epics import PV, caget, caput
from p4p.client.thread import Context  #  (2024-2.3-py311-tiled)

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets


usage = """
GUI for tomography setup: live detector view, move the rotation stage to 0/180 degree,
take images at 0 and 180 degree, overlay the flipped 180-degree image on the 0-degree
image and drag it horizontally to find the shift (and the center of rotation); center the
sample; and find/correct the roll and tilt of the rotation axis from a scan of a dense sphere.
"""

parser = argparse.ArgumentParser(description=usage)
parser.add_argument("--fps", dest="fps", help="Max refresh rate of the live display. Default is 10",
                    type=float, required=False, default=10.0)
args = parser.parse_args()

# Camera name -> PVA image channel, cam PV prefix and the camera-rotation motor (for roll correction).
# Selectable in the GUI (first one is the default).
CAMERAS = {
    "Kinetix 1": {"pva": "XF:27ID1-BI{Kinetix-Det:1}Pva1:Image",
                  "cam": "XF:27ID1-BI{Kinetix-Det:1}cam1:",
                  "cam_rot": "XF:27IDF-OP:1{OPT:1-Ax:CamRot}Mtr.VAL",
                  "pitch_sign": 1,  # sample tower pitch correction: new = current + sign * tilt
                  "pixel_sizes": (0.65, 1.3)},  # micron
    "Kinetix 3": {"pva": "XF:27ID1-BI{Kinetix-Det:3}Pva1:Image",
                  "cam": "XF:27ID1-BI{Kinetix-Det:3}cam1:",
                  "cam_rot": "XF:27IDF-OP:1{OPT:2-Ax:CamRot}Mtr.VAL",
                  "pitch_sign": -1,
                  "pixel_sizes": (6.5, 13.0)},  # micron
}
ROTATION_STAGE_PREFIX = "XF:27IDF-OP:1{MC:5-Ax:4}Mtr."
FRAME_TIMEOUT = 10.0  # seconds to wait for a fresh frame
SAMPLE_X_PREFIX = "XF:27IDF-OP:1{SMPL:1-Ax:X1}Mtr."
SAMPLE_X2_PREFIX = "XF:27IDF-OP:1{SMPL:1-Ax:X2}Mtr."
SAMPLE_Z2_PREFIX = "XF:27IDF-OP:1{SMPL:1-Ax:Z2}Mtr."
SAMPLE_Y_PREFIX = "XF:27IDF-OP:1{SMPL:1-Ax:Y}Mtr."
# Sign of the sample Y move for a vertical image drag (image rows grow downward, so dragging up gives dy < 0)
Y_DRAG_SIGN = -1
DRAG_LOCK_PIXELS = 3  # image pixels moved before the drag direction (horizontal/vertical) is locked
ANGLE_TOLERANCE = 1.0  # degree, to decide if the rotation stage is at 0/90/180/270
PHOTON_SHUTTER_OPEN_CMD = "XF:27IDA-PPS{L1-S1}Cmd:Opn-Cmd"
PHOTON_SHUTTER_CLOSE_CMD = "XF:27IDA-PPS{L1-S1}Cmd:Cls-Cmd"
PHOTON_SHUTTER_STATUS = "XF:27IDA-PPS{L1-S1}Sts:OpnCmd-Sts"
SHUTTER_TIMEOUT = 10.0  # seconds
ANGLE_0, ANGLE_180 = 0.0, 180.0  # degree
SAMPLE_ANGLES = (0.0, 180.0, 90.0, 270.0)  # degree, "Centering Sample" tab buttons (row by row)
MAX_WINDOW_SIZE = (1920, 1080)  # pixel
LAYOUT_MARGIN = 8  # pixel, space between the widgets and the border of a group/tab
LAYOUT_SPACING = 6  # pixel, space between neighbouring widgets
LAYOUT_MARGIN_BOTTOM = 4  # pixel, space between the last row of widgets and the bottom of a group

# Tomography alignment (from align_tomo.py)
SAMPLE_TOWER_PITCH = "XF:27IDF-OP:1{SMPL:1-Ax:Rx}Mtr.VAL"
FRONT_END_SHUTTER_STATUS = "XF:27IDA-PPS{Sh:FE}Sts:OpnCmd-Sts"
ALIGN_ANGLES = (0.0, 360.0)  # degree, "Tomography alignment" tab move buttons
ALIGN_LEAD = 5.0  # degree, run-up before 0 and after 360 degree
ALIGN_MAX_VELOCITY = 30.0  # degree/s
ALIGN_MIN_PROJECTIONS = 37
ALIGN_GAP_THRESHOLD = 0.8  # pixel, apply the correction only if the maximum difference is larger
ALIGN_TOLERANCE_STEP = 1.0  # degree

pg.setConfigOptions(imageAxisOrder="row-major")


class RotationStage:
    """ Methods to control the rotation stage"""
    def __init__(self, pv_prefix):
        self.stage_prefix = pv_prefix

    def get_position(self):
        position = caget(self.stage_prefix + "RBV")
        return None if position is None else float(position)

    def move_to_position(self, position):
        caput(self.stage_prefix + "VAL", position, wait=True, timeout=600)

    def move_to_position_no_wait(self, position):
        caput(self.stage_prefix + "VAL", position, wait=False)

    def get_velocity(self):
        return float(caget(self.stage_prefix + "VELO"))

    def set_velocity(self, velocity):
        caput(self.stage_prefix + "VELO", velocity, wait=True)

    def is_done(self):
        return int(caget(self.stage_prefix + "DMOV")) == 1

    def stop(self):
        caput(self.stage_prefix + "STOP", 1)

    def move_between_positions_with_triggering(self, lead, start, stop, list_angle, callback):
        """
        Move continuously from start - lead to stop + lead and call callback() each time the stage
        passes an angle in list_angle. Raise an error if the stage stops before the end.
        """
        results = []
        list_angle = np.asarray(list_angle)
        index = 0
        self.move_to_position(start - lead)
        self.move_to_position_no_wait(stop + lead)
        t0 = time.time()
        while self.is_done() and time.time() - t0 < 5.0:
            time.sleep(0.01)  # wait for the move to start
        while index < len(list_angle):
            current_position = self.get_position()
            if current_position >= list_angle[index]:
                results.append(callback(index, current_position))
                print(f" Angle: {current_position:7.2f}")
                index += 1
            elif self.is_done():
                if current_position >= stop + lead - ALIGN_TOLERANCE_STEP:
                    break  # Stage stopped at the end before all angles were captured
                raise RuntimeError(f"Rotation stage stopped at {current_position:.2f} deg during the scan!")
            else:
                time.sleep(0.001)
        return results


class Camera:
    """Keep the latest frame from the PVA image monitor."""
    def __init__(self, pva_name):
        self.ctx = Context("pva")
        self.pva_name = pva_name
        self._cond = threading.Condition()
        self.frame = None
        self.frame_count = 0
        self.sub = self.ctx.monitor(pva_name, self._on_frame)

    def _on_frame(self, value):
        if isinstance(value, Exception):
            print(f"Camera monitor: {value!r}")
            return
        with self._cond:
            self.frame = np.asarray(value)
            self.frame_count += 1
            self._cond.notify_all()

    def latest(self):
        with self._cond:
            return self.frame, self.frame_count

    def wait_new_frame(self, n_new=2, timeout=FRAME_TIMEOUT):
        """
        Wait for n_new frames after this call so the returned frame was exposed
        after the stage stopped. Fall back to a direct get on timeout.
        """
        with self._cond:
            target = self.frame_count + n_new
            if self._cond.wait_for(lambda: self.frame_count >= target, timeout):
                return self.frame.copy()
        print("No new frame from the monitor (is the camera acquiring?), using a direct get instead!")
        return np.asarray(self.ctx.get(self.pva_name)).copy()

    def close(self):
        self.sub.close()
        self.ctx.close()


class DraggableImageItem(pg.ImageItem):
    """ImageItem that can only be dragged horizontally, in whole pixels."""
    sigDragged = QtCore.Signal(int)
    sigDragFinished = QtCore.Signal(int)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._start_x = 0.0
        self.drag_enabled = True

    def mouseDragEvent(self, ev):
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        if not self.drag_enabled:
            return
        parent = self.parentItem()
        if ev.isStart():
            self._start_x = self.pos().x()
        p0 = parent.mapFromScene(ev.buttonDownScenePos())
        p1 = parent.mapFromScene(ev.scenePos())
        new_x = int(round(self._start_x + p1.x() - p0.x()))
        self.setPos(float(new_x), 0.0)
        self.sigDragged.emit(new_x)
        if ev.isFinish():
            self.sigDragFinished.emit(new_x)


class DragReporterImageItem(pg.ImageItem):
    """
    ImageItem that reports mouse drags (dx, dy in whole pixels) without moving itself.
    The drag is locked to its dominant direction: one of dx, dy is always 0.
    Disabled by default, so the view pans as usual.
    """
    sigDragStarted = QtCore.Signal()
    sigDragged = QtCore.Signal(int, int)
    sigDragFinished = QtCore.Signal(int, int)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.drag_enabled = False
        self.drag_blocked = False
        self._axis = None  # "x" or "y", locked for the whole drag

    def mouseDragEvent(self, ev):
        if not self.drag_enabled or ev.button() != QtCore.Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        # Accept but do nothing while blocked, so the view does not pan instead
        ev.accept()
        if self.drag_blocked:
            return
        parent = self.parentItem()
        if ev.isStart():
            self._axis = None
            self.sigDragStarted.emit()
        p0 = parent.mapFromScene(ev.buttonDownScenePos())
        p1 = parent.mapFromScene(ev.scenePos())
        dx = int(round(p1.x() - p0.x()))
        dy = int(round(p1.y() - p0.y()))
        # Pick the direction once the mouse has moved enough, then keep it until the drop
        if self._axis is None and max(abs(dx), abs(dy)) >= DRAG_LOCK_PIXELS:
            self._axis = "x" if abs(dx) >= abs(dy) else "y"
        if self._axis == "x":
            dy = 0
        elif self._axis == "y":
            dx = 0
        else:
            dx = dy = 0
        self.sigDragged.emit(dx, dy)
        if ev.isFinish():
            self.sigDragFinished.emit(dx, dy)


class SquareButton(QtWidgets.QPushButton):
    """Push button that fills its grid cell(s) vertically and keeps width == height."""
    def sizeHint(self):
        # Height 0 so the button never makes the rows taller; it is stretched to fill them
        return QtCore.QSize(super().sizeHint().width(), 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        side = max(self.height(), super().sizeHint().width())
        if self.width() != side:
            self.setFixedWidth(side)


def make_group(title, rows):
    """
    Group box with the widgets in a grid; all cells have the same width.
    A cell given as (widget, row_span) is drawn as a square button spanning row_span rows.
    """
    box = QtWidgets.QGroupBox(title)
    grid = QtWidgets.QGridLayout(box)
    grid.setContentsMargins(LAYOUT_MARGIN, LAYOUT_MARGIN, LAYOUT_MARGIN, LAYOUT_MARGIN_BOTTOM)
    grid.setHorizontalSpacing(LAYOUT_SPACING)
    grid.setVerticalSpacing(LAYOUT_SPACING)
    widgets = [w for row in rows for w in row if w is not None and not isinstance(w, tuple)]
    cell_width = max(w.sizeHint().width() for w in widgets)
    cell_height = max(w.sizeHint().height() for w in widgets)
    for r, row in enumerate(rows):
        for c, w in enumerate(row):
            if w is None:
                continue
            if isinstance(w, tuple):
                w, span = w
                w.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Preferred)
                w.setMinimumHeight(1)
                w.setFixedWidth(max(w.sizeHint().width(), span * cell_height))
                grid.addWidget(w, r, c, span, 1)
                continue
            w.setMinimumWidth(cell_width)
            w.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
            grid.addWidget(w, r, c)
            grid.setColumnStretch(c, 1)
            grid.setColumnMinimumWidth(c, cell_width)
    return box


def label_cell(text, widget):
    """A label and a widget packed into one grid cell."""
    cell = QtWidgets.QWidget()
    box = QtWidgets.QHBoxLayout(cell)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(LAYOUT_SPACING)
    cell.label = QtWidgets.QLabel(text)
    box.addWidget(cell.label)
    box.addWidget(widget, stretch=1)
    return cell


def align_label_cells(cells):
    """Give the labels of these label cells the same width, so their input widgets line up."""
    width = max(cell.label.sizeHint().width() for cell in cells)
    for cell in cells:
        cell.label.setFixedWidth(width)
    return cells


def clean_image(binary_image, size_threshold=100):
    """Clean binary image."""
    # Clear objects connected to the border and fill holes
    binary_image = segmentation.clear_border(binary_image)
    binary_image = ndi.binary_opening(binary_image, iterations=2)
    binary_image = ndi.binary_fill_holes(binary_image)
    # Keep objects larger than the size threshold
    label_image = measure.label(binary_image)
    size_mask = np.zeros_like(binary_image, dtype=bool)
    for prop in measure.regionprops(label_image):
        if prop.area >= size_threshold:
            size_mask[label_image == prop.label] = True
    return np.logical_and(binary_image, size_mask)


def fit_points_to_ellipse(x, y):
    if len(x) != len(y):
        raise ValueError("x and y must have the same length!!!")
    A = np.array([x ** 2, x * y, y ** 2, x, y, np.ones_like(x)]).T
    vh = np.linalg.svd(A, full_matrices=False)[-1]
    a0, b0, c0, d0, e0, f0 = vh.T[:, -1]
    denom = b0 ** 2 - 4 * a0 * c0
    msg = "Can't fit to an ellipse!!!"
    if denom == 0:
        raise ValueError(msg)
    xc = (2 * c0 * d0 - b0 * e0) / denom
    yc = (2 * a0 * e0 - b0 * d0) / denom
    roll_angle = np.rad2deg(np.arctan2(c0 - a0 - np.sqrt((a0 - c0) ** 2 + b0 ** 2), b0))
    if roll_angle > 90.0:
        roll_angle = - (180 - roll_angle)
    if roll_angle < -90.0:
        roll_angle = (180 + roll_angle)
    a_term = 2 * (a0 * e0 ** 2 + c0 * d0 ** 2 - b0 * d0 * e0 + denom * f0) * (
            a0 + c0 + np.sqrt((a0 - c0) ** 2 + b0 ** 2))
    if a_term < 0.0:
        raise ValueError(msg)
    a_major = -2 * np.sqrt(a_term) / denom
    b_term = 2 * (a0 * e0 ** 2 + c0 * d0 ** 2 - b0 * d0 * e0 + denom * f0) * (
            a0 + c0 - np.sqrt((a0 - c0) ** 2 + b0 ** 2))
    if b_term < 0.0:
        raise ValueError(msg)
    b_minor = -2 * np.sqrt(b_term) / denom
    if a_major < b_minor:
        a_major, b_minor = b_minor, a_major
        if roll_angle < 0.0:
            roll_angle = 90 + roll_angle
        else:
            roll_angle = -90 + roll_angle
    return roll_angle, a_major, b_minor, xc, yc


def identify_sign_tilt_angle(x, y):
    """
    Find the two points at the furthest distance, perform linear fit using these points,
    and get the sign of the tilt angle from the side of the other points.
    """
    data_points = np.asarray(list(zip(x, y)))
    max_dist = 0
    index1, index2 = 0, 0
    for i in range(len(data_points)):
        for j in range(i + 1, len(data_points)):
            dist = np.linalg.norm(data_points[i] - data_points[j])
            if dist > max_dist:
                max_dist = dist
                index1, index2 = i, j
    x_furthest = [data_points[index1][0], data_points[index2][0]]
    y_furthest = [data_points[index1][1], data_points[index2][1]]
    slope, intercept = np.polyfit(x_furthest, y_furthest, 1)
    min_index, max_index = min(index1, index2), max(index1, index2)
    y_dis = [data_points[i, 1] - (slope * data_points[i, 0] + intercept) for i in range(min_index, max_index + 1)]
    return 1 if np.median(np.asarray(y_dis)) < 0 else -1


def calculate_roll_tilt(proj_data, crop, method="ellipse", ratio=1.0):
    """
    Calculate the roll and tilt angles (degree) from a scan of a sphere over [0, 360] degree.
    crop = (top, bottom, left, right), cropped from the image borders.
    Return a dict with the angles, the maximum difference (pixel) and, for display, the sphere
    centers and the fitted curve in full-image coordinates.
    """
    (depth, height, width) = proj_data.shape
    if depth < ALIGN_MIN_PROJECTIONS - 1:
        raise ValueError(f"Please increase the number of projections: {depth}. It must be > 36")
    crop_top, crop_bottom, crop_left, crop_right = crop
    left, right = crop_left, width - crop_right
    top, bottom = crop_top, height - crop_bottom
    if right - left <= 1:
        raise ValueError("Please check the crop left and right. Note that the image is cropped from the border!")
    height_cr = bottom - top
    if height_cr <= 1:
        raise ValueError("Please check the crop top and bottom. Note that the image is cropped from the border!")
    # Only the cropped region is used, so compute the flat on it only
    flat = np.median(proj_data[:, top:bottom, left:right], axis=0).astype(np.float32)
    flat[flat == 0.0] = np.mean(flat)
    fit_ellipse = method == "ellipse"
    list_angle = np.linspace(0, 360, depth)

    x_centers, y_centers = [], []
    print("\n=============================================")
    print("Extract the sphere and get its center-of-mass\n")
    for i, img in enumerate(proj_data):
        mat = img[top:bottom, left:right] / flat
        mat = ndi.gaussian_filter(mat, 5)
        threshold = calib.calculate_threshold(mat, bgr='bright')
        mat_bin0 = clean_image(calib.binarize_image(mat, threshold=ratio * threshold, bgr='bright'))
        if np.sum(mat_bin0) < 20.0:
            raise ValueError(f"No binary sphere detected in image {i}!\nAdjust the ratio of the threshold "
                             f"(current: {ratio}, threshold: {threshold:.4f}) or the crop to get the sphere.")
        sphere_size = calib.get_dot_size(mat_bin0, size_opt="max")
        mat_bin = calib.select_dot_based_size(mat_bin0, sphere_size)
        (y_cen, x_cen) = ndi.center_of_mass(mat_bin)
        x_centers.append(x_cen)
        y_centers.append(height_cr - y_cen)
        print(f"  ---> Done image: {i:3} | Angle: {list_angle[i]:7.2f} | Center X: {x_cen:8.2f} | "
              f"Center Y: {y_cen:8.2f}")
    x = np.float32(x_centers)
    y = np.float32(y_centers)

    # Calculate the tilt and roll using an ellipse-fit or a linear-fit method
    if fit_ellipse:
        (a, b) = np.polyfit(x, y, 1)[:2]
        dist_list = ndi.gaussian_filter1d(np.abs(a * x - y + b) / np.sqrt(a ** 2 + 1), 2)
        if np.max(dist_list) < 1.0:
            fit_ellipse = False
            print("\nDistances of points to a fitted line is small, use a linear-fit method instead!\n")
    if fit_ellipse:
        try:
            roll_angle, major_axis, minor_axis, xc, yc = fit_points_to_ellipse(x, y)
            tilt_angle = np.rad2deg(np.arctan2(minor_axis, major_axis))
        except ValueError:
            fit_ellipse = False
            print("\nCan't fit points to an ellipse, use a linear-fit method instead!\n")
    if not fit_ellipse:
        (a, b) = np.polyfit(x, y, 1)[:2]
        dist_list = ndi.gaussian_filter1d(np.abs(a * x - y + b) / np.sqrt(a ** 2 + 1), 2)
        appr_major = np.max(np.asarray([np.sqrt((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2)
                                        for i in range(len(x)) for j in range(i + 1, len(x))]))
        appr_minor = 2.0 * np.max(dist_list)
        tilt_angle = np.rad2deg(np.arctan2(appr_minor, appr_major))
        roll_angle = np.rad2deg(np.arctan(a))
    tilt_angle = abs(tilt_angle) * identify_sign_tilt_angle(x, y)
    pixel_gap = float(np.max(y) - np.min(y))
    print("=============================================")
    print(f"Roll angle: {roll_angle} degree")
    print(f"Tilt angle: {tilt_angle} degree")
    print(f"Maximum y-difference: {pixel_gap} pixel")
    print("=============================================\n")

    if fit_ellipse:
        angle = np.radians(roll_angle)
        theta = np.linspace(0, 2 * np.pi, 200)
        x_fit = (xc + 0.5 * major_axis * np.cos(theta) * np.cos(angle)
                 - 0.5 * minor_axis * np.sin(theta) * np.sin(angle))
        y_fit = (yc + 0.5 * major_axis * np.cos(theta) * np.sin(angle)
                 + 0.5 * minor_axis * np.sin(theta) * np.cos(angle))
    else:
        x_fit = np.array([np.min(x), np.max(x)])
        y_fit = a * x_fit + b
    # Coordinates as in align_tomo.py's plot: x, y of the sphere centers in the cropped image (y upward)
    return {"roll": float(roll_angle), "tilt": float(tilt_angle), "gap": pixel_gap,
            "method": "ellipse" if fit_ellipse else "linear",
            "points": (x, y), "curve": (x_fit, y_fit)}


class Hardware(QtCore.QObject):
    """Camera, stages and shutter shared by all tabs. Only one blocking task runs at a time."""
    sigPosition = QtCore.Signal(float)
    sigMoving = QtCore.Signal(bool)
    sigSampleX = QtCore.Signal(float)
    sigSampleX2 = QtCore.Signal(float)
    sigSampleZ2 = QtCore.Signal(float)
    sigSampleY = QtCore.Signal(float)
    sigShutter = QtCore.Signal(bool)
    sigBusy = QtCore.Signal(bool)
    sigMessage = QtCore.Signal(str)
    _sigTaskDone = QtCore.Signal(str, bool, object)

    def __init__(self, camera, rot_stage):
        super().__init__()
        self.camera = camera
        self.rot_stage = rot_stage
        self.busy = False
        self.pvs = []
        self._sigTaskDone.connect(self._on_task_done)

    def start(self):
        """Start the PV monitors (call after all tabs are connected to the signals)."""
        # CA callbacks run in a CA thread, so forward them to the GUI thread via signals
        def forward(signal, convert):
            def callback(value=None, **kwargs):
                if value is not None:
                    signal.emit(convert(value))
            return callback
        prefix = self.rot_stage.stage_prefix
        self.pvs = [
            PV(prefix + "RBV", auto_monitor=True, callback=forward(self.sigPosition, float)),
            PV(prefix + "DMOV", auto_monitor=True, callback=forward(self.sigMoving, lambda v: int(v) == 0)),
            PV(SAMPLE_X_PREFIX + "RBV", auto_monitor=True, callback=forward(self.sigSampleX, float)),
            PV(SAMPLE_X2_PREFIX + "RBV", auto_monitor=True, callback=forward(self.sigSampleX2, float)),
            PV(SAMPLE_Z2_PREFIX + "RBV", auto_monitor=True, callback=forward(self.sigSampleZ2, float)),
            PV(SAMPLE_Y_PREFIX + "RBV", auto_monitor=True, callback=forward(self.sigSampleY, float)),
            PV(PHOTON_SHUTTER_STATUS, auto_monitor=True, callback=forward(self.sigShutter, lambda v: int(v) == 1)),
        ]

    def run_task(self, name, func, on_done=None):
        """Run a blocking task in a thread; on_done(success) is called in the GUI thread."""
        if self.busy:
            self.sigMessage.emit(f"Busy, can't start: {name}")
            return False
        self.busy = True
        self.sigBusy.emit(True)
        self.sigMessage.emit(f"{name} ...")

        def worker():
            try:
                func()
                self._sigTaskDone.emit(f"{name}: done", True, on_done)
            except Exception as e:
                self._sigTaskDone.emit(f"{name}: FAILED - {e!r}", False, on_done)
        threading.Thread(target=worker, daemon=True).start()
        return True

    def _on_task_done(self, msg, success, on_done):
        self.busy = False
        self.sigBusy.emit(False)
        print(msg)
        self.sigMessage.emit(msg)
        if on_done is not None:
            on_done(success)

    def move_rotation(self, angle, on_done=None):
        return self.run_task(f"Move to {angle:g} deg", lambda: self.rot_stage.move_to_position(angle), on_done)

    def stop_rotation(self):
        self.rot_stage.stop()

    @staticmethod
    def stop_motor(prefix):
        caput(prefix + "STOP", 1)

    def move_motor(self, name, prefix, target, on_done=None):
        return self.run_task(f"Move {name} to {target:.4f} mm",
                             lambda: caput(prefix + "VAL", target, wait=True, timeout=600), on_done)

    def toggle_shutter(self):
        if self.busy:
            self.sigMessage.emit("Busy, can't operate the shutter now.")
            return
        status = caget(PHOTON_SHUTTER_STATUS)
        if status is None:
            self.sigMessage.emit("Can't read photon shutter status!")
            return
        want_open = int(status) != 1
        cmd = PHOTON_SHUTTER_OPEN_CMD if want_open else PHOTON_SHUTTER_CLOSE_CMD
        name = "Open photon shutter" if want_open else "Close photon shutter"

        def toggle():
            caput(cmd, 1, wait=True)
            t0 = time.time()
            while (caget(PHOTON_SHUTTER_STATUS) == 1) != want_open:
                if time.time() - t0 > SHUTTER_TIMEOUT:
                    raise RuntimeError(f"Can't {name.lower()}!!!")
                time.sleep(0.5)
        self.run_task(name, toggle)

    def set_camera(self, camera):
        """Replace the camera (only when no task is running)."""
        old, self.camera = self.camera, camera
        if old is not None:
            old.close()

    def close(self):
        """Stop PV monitors and the camera stream. Safe to call more than once."""
        pvs, self.pvs = self.pvs, []
        for pv in pvs:
            try:
                pv.clear_callbacks()
                pv.disconnect()
            except Exception as e:
                print(f"Closing PV {pv.pvname}: {e!r}")
        if self.camera is not None:
            try:
                self.camera.close()
            except Exception as e:
                print(f"Closing camera: {e!r}")
            self.camera = None


class ImageViewer(QtWidgets.QWidget):
    """
    Live image with a yellow center crosshair, histogram and an optional draggable overlay.
    Shared by all tabs. Drag signals:
      sigShiftChanged / sigShiftDropped: dragging the live image (snapshot follows the mouse)
      sigOverlayDragged / sigOverlayDropped: dragging the red overlay/snapshot itself
    """
    sigShiftChanged = QtCore.Signal(int, int)
    sigShiftDropped = QtCore.Signal(int, int)
    sigOverlayDragged = QtCore.Signal(int)
    sigOverlayDropped = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.ci.setContentsMargins(0, 0, 0, 0)
        self.glw.ci.setSpacing(0)
        self.view = self.glw.addViewBox(lockAspect=True, invertY=True)
        self.view.setDefaultPadding(0.0)
        self.img_base = DragReporterImageItem()
        self.img_overlay = DraggableImageItem()
        self.img_overlay.setZValue(10)
        self.img_overlay.setOpacity(0.5)
        self.img_overlay.setVisible(False)
        self.img_overlay.setLookupTable(self._make_lut((1.0, 0.2, 0.2)))
        self.view.addItem(self.img_base)
        # Ignore the overlay bounds so dragging it does not make the view auto-zoom out
        self.view.addItem(self.img_overlay, ignoreBounds=True)
        pen = pg.mkPen((255, 255, 0), width=2)
        self.cross_v = pg.InfiniteLine(angle=90, movable=False, pen=pen)
        self.cross_h = pg.InfiniteLine(angle=0, movable=False, pen=pen)
        for line in (self.cross_v, self.cross_h):
            line.setZValue(1000)
            self.view.addItem(line, ignoreBounds=True)
        self.img_base.sigImageChanged.connect(self._update_crosshair)
        self.hist = pg.HistogramLUTItem(image=self.img_base)
        self.glw.addItem(self.hist)
        # Page 0: image display. Page 1: plot of the tomography alignment results.
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "x (pixel)")
        self.plot.setLabel("left", "y (pixel)")
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.glw)
        self.stack.addWidget(self.plot)
        layout.addWidget(self.stack)
        self.overlay_mode = False
        self._need_levels = True
        self.contrast_mode = "auto"  # last chosen contrast: "auto" (Auto levels) or "full" (Reset contrast)
        self.img_base.sigDragStarted.connect(self._on_live_drag_started)
        self.img_base.sigDragged.connect(self._on_live_dragged)
        self.img_base.sigDragFinished.connect(self.sigShiftDropped.emit)
        self.img_overlay.sigDragged.connect(self.sigOverlayDragged.emit)
        self.img_overlay.sigDragFinished.connect(self.sigOverlayDropped.emit)

    @staticmethod
    def _make_lut(rgb):
        ramp = np.linspace(0, 255, 256)
        return np.stack([ramp * c for c in rgb], axis=1).astype(np.uint8)

    @staticmethod
    def auto_levels_of(img):
        lo, hi = np.percentile(img[::4, ::4], (0.5, 99.5))
        return float(lo), float(hi) if hi > lo else float(lo) + 1.0

    def show_live_frame(self, frame):
        if self.overlay_mode:
            return
        if self._need_levels:
            self.img_base.setImage(frame, autoLevels=False)
            self._apply_levels(*self._levels_for_mode(frame))
            self._need_levels = False
        else:
            self.img_base.setImage(frame, autoLevels=False)

    def _levels_for_mode(self, img):
        if self.contrast_mode == "full":
            return float(np.min(img)), float(np.max(img))
        return self.auto_levels_of(img)

    def _update_crosshair(self):
        img = self.img_base.image
        visible = img is not None and not self.overlay_mode
        if visible:
            height, width = img.shape[:2]
            self.cross_v.setPos(width / 2.0)
            self.cross_h.setPos(height / 2.0)
        self.cross_v.setVisible(visible)
        self.cross_h.setVisible(visible)

    def show_overlay(self, base, overlay, shift=0):
        self.overlay_mode = True
        levels = self._levels_for_mode(base)
        self.img_base.setImage(base, levels=levels)
        self.img_overlay.setImage(overlay, levels=levels)
        self.img_overlay.setPos(float(shift), 0.0)
        self.img_overlay.setVisible(True)

    def back_to_live(self):
        was_overlay = self.overlay_mode
        self.overlay_mode = False
        self.stack.setCurrentWidget(self.glw)
        self.img_overlay.clear()
        self.img_overlay.setVisible(False)
        self.img_overlay.setPos(0.0, 0.0)
        if was_overlay:
            # Base image was a taken image: reset levels and zoom for the live frames.
            # A live-drag snapshot keeps the current live levels and zoom.
            self._need_levels = True
            self.view.enableAutoRange()

    def show_accumulated(self, img, first=False):
        """
        Show an accumulated image instead of the live image (live updates pause until back_to_live).
        first=True starts a new accumulation: set the contrast for it.
        """
        self.stack.setCurrentWidget(self.glw)
        self.img_overlay.clear()
        self.img_overlay.setVisible(False)
        if first or not self.overlay_mode:
            self.overlay_mode = True
            self.img_base.setImage(img, autoLevels=False)
            self._apply_levels(*self._levels_for_mode(img))
        else:
            self.img_base.setImage(img, autoLevels=False)

    def show_result_plot(self, x, y, x_fit, y_fit, title):
        """Show the sphere centers (numbered) and the fitted curve as a plot instead of the image."""
        self.overlay_mode = True  # keep live frames paused
        self.plot.clear()
        self.plot.plot(x_fit, y_fit, pen=pg.mkPen("r", width=2))
        self.plot.plot(x, y, pen=None, symbol="o", symbolSize=14,
                       symbolBrush=pg.mkBrush(0, 255, 255, 200), symbolPen=pg.mkPen("c"))
        for i, (xi, yi) in enumerate(zip(x, y)):
            text = pg.TextItem(str(i), color="r", anchor=(0.5, 0.5))
            text.setPos(float(xi), float(yi))
            self.plot.addItem(text)
        self.plot.setTitle(title)
        self.plot.autoRange()
        self.stack.setCurrentWidget(self.plot)

    def reset_display(self):
        """Clear any overlay and re-fit zoom/levels on the next live frame (e.g. after a camera change)."""
        self.back_to_live()
        self._need_levels = True
        self.view.enableAutoRange()

    def set_live_drag(self, enabled):
        """Allow dragging the live image horizontally (a snapshot follows the mouse)."""
        self.img_base.drag_enabled = enabled

    def set_drag_blocked(self, blocked):
        """Block dragging the live image and its snapshot (e.g. while a stage is moving)."""
        self.img_base.drag_blocked = blocked
        self.img_overlay.drag_enabled = not blocked

    def _on_live_drag_started(self):
        if self.img_base.image is None:
            return
        self.img_overlay.setImage(self.img_base.image.copy(), levels=self.img_base.getLevels())
        self.img_overlay.setPos(0.0, 0.0)
        self.img_overlay.setVisible(True)

    def _on_live_dragged(self, dx, dy):
        self.img_overlay.setPos(float(dx), float(dy))
        self.sigShiftChanged.emit(dx, dy)

    def set_overlay_opacity(self, percent):
        self.img_overlay.setOpacity(percent / 100.0)

    def _apply_levels(self, lo, hi):
        hi = hi if hi > lo else lo + 1.0
        self.hist.setLevels(lo, hi)
        self.img_base.setLevels((lo, hi))
        if self.img_overlay.isVisible():
            self.img_overlay.setLevels((lo, hi))

    def auto_levels(self):
        self.contrast_mode = "auto"
        if self.img_base.image is not None:
            self._apply_levels(*self.auto_levels_of(self.img_base.image))

    def reset_contrast(self):
        """Full min/max contrast and zoom out to show the full image."""
        self.contrast_mode = "full"
        self.view.autoRange(padding=0.0)
        images = [self.img_base.image]
        if self.img_overlay.isVisible():
            images.append(self.img_overlay.image)
        images = [img for img in images if img is not None]
        if images:
            self._apply_levels(float(min(np.min(img) for img in images)),
                               float(max(np.max(img) for img in images)))


class BaseTab(QtWidgets.QWidget):
    """
    Controls of one tab. The image viewer, pixel size and status line belong to the main window
    and are shared by all tabs; only the active tab reacts to drags on the viewer.
    """
    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.hw = main.hw
        self.viewer = main.viewer
        self.active = False
        self.lbl_pos = QtWidgets.QLabel("---")
        self.lbl_pos.setStyleSheet("color: red;")
        self._rot_position = None
        self._rot_moving = False
        self.busy_widgets = []

        self.btn_stop = QtWidgets.QPushButton("Stop stage")
        self.btn_stop.clicked.connect(self.hw.stop_rotation)

        self.hw.sigPosition.connect(self._on_rot_position)
        self.hw.sigMoving.connect(self._on_moving)
        self.hw.sigBusy.connect(self._on_busy)

    @property
    def pixel_size(self):
        return self.main.pixel_size

    def set_status(self, text):
        self.main.set_status(text)

    def set_groups(self, groups):
        hbox = QtWidgets.QHBoxLayout(self)
        hbox.setContentsMargins(LAYOUT_MARGIN, LAYOUT_MARGIN, LAYOUT_MARGIN, LAYOUT_MARGIN)
        hbox.setSpacing(LAYOUT_MARGIN)
        for group in groups:
            hbox.addWidget(group, stretch=1)

    def activate(self):
        """Called when this tab becomes the current tab."""
        self.active = True

    def deactivate(self):
        """Called when another tab becomes the current tab."""
        self.back_to_live()
        self.active = False

    def on_pixel_size_changed(self):
        pass

    def make_move_button(self, angle):
        btn = QtWidgets.QPushButton(f"Move to {angle:g} deg")
        btn.clicked.connect(lambda: self.hw.move_rotation(angle))
        self.busy_widgets.append(btn)
        return btn

    def back_to_live(self):
        self.viewer.back_to_live()

    def move_relative(self, name, prefix, offset):
        """Go back to live, then move the motor by offset (mm)."""
        if self.hw.busy:
            self.set_status(f"Busy, can't move {name} now.")
            return
        if offset == 0.0:
            self.set_status(f"{name} offset is 0, nothing to move.")
            return
        current = caget(prefix + "RBV")
        if current is None:
            self.set_status(f"Can't read {name} position!")
            return
        target = float(current) + offset
        print(f"Move {name}: {current:.4f} -> {target:.4f} mm (offset {offset:+.4f} mm)")
        self.back_to_live()
        self.hw.move_motor(name, prefix, target)

    def _on_busy(self, busy):
        for w in self.busy_widgets:
            w.setEnabled(not busy)

    def _on_rot_position(self, position):
        self._rot_position = position
        self._refresh_rot_label()

    def _on_moving(self, moving):
        self._rot_moving = moving
        self._refresh_rot_label()

    def _refresh_rot_label(self):
        text = "---" if self._rot_position is None else f"{self._rot_position:.2f}"
        self.lbl_pos.setText(text + (" (moving)" if self._rot_moving else ""))


class AxisCenteringTab(BaseTab):
    """Take 0/180-degree images, overlay the flipped 180 image and drag it to find the rotation axis."""
    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.img0 = None
        self.img180 = None
        self.shift = 0
        self.viewer.sigOverlayDragged.connect(self._on_overlay_dragged)
        self.viewer.sigOverlayDropped.connect(self._on_overlay_dropped)

        self.btn_move0 = self.make_move_button(ANGLE_0)
        self.btn_move180 = self.make_move_button(ANGLE_180)
        self.btn_auto = QtWidgets.QPushButton("Auto 0/180 overlay")
        self.btn_auto.setToolTip("Move to 0 -> take image -> move to 180 -> take image -> show overlay")
        self.btn_auto.clicked.connect(self._auto_sequence)

        self.lbl_x1 = QtWidgets.QLabel("X1: --- mm")
        self.hw.sigSampleX.connect(lambda p: self.lbl_x1.setText(f"X1: {p:.4f} mm"))
        self.spin_x1 = QtWidgets.QDoubleSpinBox()
        self.spin_x1.setRange(-100.0, 100.0)
        self.spin_x1.setDecimals(4)
        self.spin_x1.setSingleStep(0.001)
        self.spin_x1.setSuffix(" mm")
        self.spin_x1.setToolTip("Relative move of the sample stage X1 = offset of the rotation axis "
                                "from the image center (shift / 2 * pixel size). Editable.")
        self.btn_move_x1 = QtWidgets.QPushButton("Move X1 by offset")
        self.btn_move_x1.clicked.connect(self._move_sample_x)
        self.busy_widgets += [self.btn_auto, self.btn_move_x1]

        self.set_groups([
            make_group("Rotation stage control", [
                [self.btn_move0, self.btn_move180, QtWidgets.QLabel("Position:")],
                [self.btn_auto, self.btn_stop, self.lbl_pos]]),
            make_group("Sample X1 stage", [
                [label_cell("Relative move:", self.spin_x1), QtWidgets.QLabel("Position:")],
                [self.btn_move_x1, self.lbl_x1]]),
        ])

    def activate(self):
        super().activate()
        if self.img0 is not None and self.img180 is not None:
            # 0/180 sequence finished while another tab was shown
            self._show_overlay()
        else:
            self.set_status("Live - use 'Auto 0/180 overlay', then drag the red image horizontally")

    def on_pixel_size_changed(self):
        self._update_cor_label(self.shift)

    def _show_overlay(self):
        if self.img0 is None or self.img180 is None:
            self.set_status("Need both 0 and 180-degree images first!")
            return
        if self.img0.shape != self.img180.shape:
            self.set_status("0 and 180-degree images have different shapes!")
            return
        self.viewer.show_overlay(self.img0, np.fliplr(self.img180), self.shift)
        self._update_cor_label(self.shift)

    def back_to_live(self):
        self.img0 = None
        self.img180 = None
        self.shift = 0
        self.viewer.back_to_live()
        self._update_cor_label(0)
        if self.active:
            self.set_status("Live (taken images removed)")

    def _offset_mm(self, shift):
        return shift / 2.0 * self.pixel_size / 1000.0

    def _cor(self, shift):
        # Feature at x (0 deg) appears at x - shift in the flipped 180 image
        # => center of rotation = (width - 1) / 2 + shift / 2
        return (self.img0.shape[-1] - 1) / 2.0 + shift / 2.0

    def _on_overlay_dragged(self, shift):
        if not self.active:
            return
        self.shift = shift
        self._update_cor_label(shift)

    def _on_overlay_dropped(self, shift):
        if not self.active:
            return
        print(f"Horizontal shift of the flipped 180-degree image: {shift} pixels "
              f"({shift * self.pixel_size:.2f} micron, pixel size {self.pixel_size} micron)")
        if self.img0 is not None:
            print(f"  -> Center of rotation: {self._cor(shift):.1f} px "
                  f"(offset from the image center: {shift / 2.0:.1f} px = "
                  f"{self._offset_mm(shift):.4f} mm)")

    def _update_cor_label(self, shift):
        self.spin_x1.setValue(self._offset_mm(shift))
        if self.active and self.viewer.overlay_mode and self.img0 is not None:
            self.set_status(
                f"Overlay (gray: 0 deg, red: flipped 180 deg) - drag the red image horizontally. "
                f"Shift: {shift} px ({shift * self.pixel_size:.2f} um) | "
                f"Center of rotation: {self._cor(shift):.1f} px "
                f"(image center: {(self.img0.shape[-1] - 1) / 2.0:.1f}, "
                f"offset: {self._offset_mm(shift):.4f} mm)")

    def _auto_sequence(self):
        hw = self.hw
        camera = hw.camera
        images = {}

        def sequence():
            for name, angle in (("0", ANGLE_0), ("180", ANGLE_180)):
                hw.rot_stage.move_to_position(angle)
                images[name] = camera.wait_new_frame()
                print(f"Took {name}-degree image at stage position {hw.rot_stage.get_position()} deg, "
                      f"shape {images[name].shape}")

        def done(success):
            if success:
                self.img0, self.img180 = images["0"], images["180"]
                if self.active:
                    self._show_overlay()
        hw.run_task("0/180 sequence", sequence, done)

    def _move_sample_x(self):
        self.move_relative("sample X1", SAMPLE_X_PREFIX, self.spin_x1.value())


class SampleCenteringTab(BaseTab):
    """
    Rotation moves to 0/180/90/270 degree for centering the sample.
    Dragging the live image captures a snapshot that follows the mouse (locked to the dominant direction).
    On drop, the drag (pixels * pixel size) is converted to a relative move: horizontal -> sample X2
    (at 0/180 deg) or Z2 (at 90/270 deg); vertical -> sample Y (any angle).
    """
    # Rotation angle -> (stage name, PV prefix, sign of the move)
    ANGLE_TO_STAGE = {
        0.0: ("sample X2", SAMPLE_X2_PREFIX, -1),
        180.0: ("sample X2", SAMPLE_X2_PREFIX, +1),
        90.0: ("sample Z2", SAMPLE_Z2_PREFIX, -1),
        270.0: ("sample Z2", SAMPLE_Z2_PREFIX, +1),
    }

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.viewer.sigShiftChanged.connect(self._on_shift_changed)
        self.viewer.sigShiftDropped.connect(self._on_shift_dropped)
        btn = {angle: self.make_move_button(angle) for angle in SAMPLE_ANGLES}

        self.lbl_x2 = QtWidgets.QLabel("X2: --- mm")
        self.lbl_z2 = QtWidgets.QLabel("Z2: --- mm")
        self.hw.sigSampleX2.connect(lambda p: self.lbl_x2.setText(f"X2: {p:.4f} mm"))
        self.hw.sigSampleZ2.connect(lambda p: self.lbl_z2.setText(f"Z2: {p:.4f} mm"))
        self.spin_x2 = self._make_offset_spin()
        self.spin_z2 = self._make_offset_spin()
        self.btn_move_x2 = QtWidgets.QPushButton("Move X2 by offset")
        self.btn_move_z2 = QtWidgets.QPushButton("Move Z2 by offset")
        self.btn_move_x2.clicked.connect(
            lambda: self.move_relative("sample X2", SAMPLE_X2_PREFIX, self.spin_x2.value()))
        self.btn_move_z2.clicked.connect(
            lambda: self.move_relative("sample Z2", SAMPLE_Z2_PREFIX, self.spin_z2.value()))
        self.busy_widgets += [self.btn_move_x2, self.btn_move_z2]
        # Stop buttons stay enabled while a move is running
        self.btn_stop_x2 = QtWidgets.QPushButton("Stop X2")
        self.btn_stop_z2 = QtWidgets.QPushButton("Stop Z2")
        self.btn_stop_x2.clicked.connect(lambda: self.hw.stop_motor(SAMPLE_X2_PREFIX))
        self.btn_stop_z2.clicked.connect(lambda: self.hw.stop_motor(SAMPLE_Z2_PREFIX))

        self.lbl_y = QtWidgets.QLabel("Y: --- mm")
        self.hw.sigSampleY.connect(lambda p: self.lbl_y.setText(f"Y: {p:.4f} mm"))
        self.spin_y = self._make_offset_spin()
        self.spin_y.setToolTip("Relative move of sample Y (mm). Editable.")
        self.btn_move_y = QtWidgets.QPushButton("Move Y by offset")
        self.btn_move_y.clicked.connect(
            lambda: self.move_relative("sample Y", SAMPLE_Y_PREFIX, self.spin_y.value()))
        self.busy_widgets.append(self.btn_move_y)
        self.btn_stop_y = QtWidgets.QPushButton("Stop Y")
        self.btn_stop_y.clicked.connect(lambda: self.hw.stop_motor(SAMPLE_Y_PREFIX))

        self.set_groups([
            make_group("Rotation stage control", [
                [btn[SAMPLE_ANGLES[0]], btn[SAMPLE_ANGLES[1]], self.btn_stop],
                [btn[SAMPLE_ANGLES[2]], btn[SAMPLE_ANGLES[3]], label_cell("Position:", self.lbl_pos)]]),
            make_group("Sample stage", [
                [self.lbl_x2, self.spin_x2, self.btn_move_x2, self.btn_stop_x2],
                [self.lbl_z2, self.spin_z2, self.btn_move_z2, self.btn_stop_z2]]),
            make_group("Y stage", [
                [self.lbl_y, self.spin_y],
                [self.btn_move_y, self.btn_stop_y]]),
        ])

    def activate(self):
        super().activate()
        self.viewer.set_live_drag(True)
        self._update_drag_block()
        self.set_status("Live - drag the image horizontally at 0/90/180/270 deg to move sample X2/Z2, "
                        "vertically to move sample Y")

    def deactivate(self):
        super().deactivate()
        self.viewer.set_live_drag(False)
        self.viewer.set_drag_blocked(False)

    def _update_drag_block(self):
        if self.active:
            self.viewer.set_drag_blocked(self.hw.busy or self._rot_moving)

    def _on_busy(self, busy):
        super()._on_busy(busy)
        self._update_drag_block()

    def _on_moving(self, moving):
        super()._on_moving(moving)
        self._update_drag_block()

    @staticmethod
    def _make_offset_spin():
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(-100.0, 100.0)
        spin.setDecimals(4)
        spin.setSingleStep(0.001)
        spin.setSuffix(" mm")
        spin.setToolTip("Relative move, filled from the image drag (pixels * pixel size). Editable.")
        return spin

    def back_to_live(self):
        self.viewer.back_to_live()
        if self.active:
            self.set_status("Live")

    def _stage_for_angle(self, angle):
        """Return (name, prefix, sign) if the rotation stage is at 0/90/180/270 deg, else None."""
        if angle is None:
            return None
        angle = angle % 360.0
        for ref, stage in self.ANGLE_TO_STAGE.items():
            diff = abs((angle - ref + 180.0) % 360.0 - 180.0)
            if diff <= ANGLE_TOLERANCE:
                return stage
        return None

    def _on_shift_changed(self, dx, dy):
        if self.active:
            axis, shift = ("horizontal", dx) if dx else ("vertical", dy)
            self.set_status(f"Drag ({axis}): {shift} px = {shift * self.pixel_size / 1000.0:+.4f} mm")

    def _on_shift_dropped(self, dx, dy):
        if not self.active:
            return
        self.back_to_live()  # always remove the snapshot after a drop
        if dx == 0 and dy == 0:
            return
        if dy != 0:
            # Vertical drag -> sample Y, independent of the rotation angle
            offset = Y_DRAG_SIGN * dy * self.pixel_size / 1000.0
            print(f"Image dragged vertically by {dy} pixels (pixel size {self.pixel_size} micron)")
            self.spin_y.setValue(offset)
            self.move_relative("sample Y", SAMPLE_Y_PREFIX, offset)
            return
        shift = dx
        angle = self.hw.rot_stage.get_position()
        offset_mm = shift * self.pixel_size / 1000.0
        print(f"Image dragged horizontally by {shift} pixels ({offset_mm:+.4f} mm, pixel size {self.pixel_size} "
              f"micron) at rotation angle {angle} deg")
        stage = self._stage_for_angle(angle)
        if stage is None:
            self.back_to_live()
            angle_text = "unknown" if angle is None else f"{angle:.3f}"
            QtWidgets.QMessageBox.critical(
                self, "Rotation stage not at 0/90/180/270 deg",
                f"Rotation stage is at {angle_text} deg.\n\n"
                f"Move it to 0, 90, 180 or 270 deg (within {ANGLE_TOLERANCE:g} deg) before dragging the image "
                f"horizontally to move sample X2 / Z2.")
            return
        name, prefix, sign = stage
        offset = sign * offset_mm
        (self.spin_x2 if prefix == SAMPLE_X2_PREFIX else self.spin_z2).setValue(offset)
        self.move_relative(name, prefix, offset)


class TomoAlignmentTab(BaseTab):
    """
    Scan a dense sphere over [0, 360] deg, find the roll and tilt of the rotation axis
    (ported from align_tomo.py) and optionally correct them (camera rotation and sample tower pitch).
    While scanning, the viewer shows the minimum of the captured projections; at the end it shows a plot
    of the sphere centers and the fitted curve.
    """
    sigAccumulated = QtCore.Signal(object, bool)
    sigResult = QtCore.Signal(object, str)

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.sigAccumulated.connect(self._on_accumulated)
        self.sigResult.connect(self._on_result)
        self._last_result_text = ""
        btn = {angle: self.make_move_button(angle) for angle in ALIGN_ANGLES}

        self.btn_align = QtWidgets.QPushButton("Align")
        self.btn_align.setToolTip("Scan the sphere over 0-360 deg and calculate the roll and tilt")
        self.btn_align.clicked.connect(self._align)
        self.chk_auto = QtWidgets.QCheckBox("Auto correction")
        self.chk_auto.setToolTip(f"If the maximum difference > {ALIGN_GAP_THRESHOLD} pixel, correct the camera "
                                 f"rotation (roll) and the sample tower pitch (tilt), then scan again to check")
        self.lbl_roll = QtWidgets.QLabel("Roll: --- deg")
        self.lbl_tilt = QtWidgets.QLabel("Tilt: --- deg")
        self.lbl_gap = QtWidgets.QLabel("Max y-diff: --- px")
        self.busy_widgets += [self.btn_align, self.chk_auto]

        self.spin_nproj = QtWidgets.QSpinBox()
        self.spin_nproj.setRange(ALIGN_MIN_PROJECTIONS, 3600)
        self.spin_nproj.setValue(ALIGN_MIN_PROJECTIONS)
        self.spin_ratio = QtWidgets.QDoubleSpinBox()
        self.spin_ratio.setRange(0.01, 10.0)
        self.spin_ratio.setSingleStep(0.05)
        self.spin_ratio.setValue(1.0)
        self.spin_ratio.setToolTip("To adjust the threshold for binarization")
        self.spin_crop = {}
        for name, default in (("top", 500), ("bottom", 500), ("left", 0), ("right", 0)):
            spin = QtWidgets.QSpinBox()
            spin.setRange(0, 100000)
            spin.setValue(default)
            spin.setSuffix(" px")
            spin.setToolTip(f"Crop {name} (from the image border)")
            self.spin_crop[name] = spin
        self.busy_widgets += [self.spin_nproj, self.spin_ratio, *self.spin_crop.values()]
        params = align_label_cells([
            label_cell("Crop top:", self.spin_crop["top"]), label_cell("Crop bottom:", self.spin_crop["bottom"]),
            label_cell("Projections:", self.spin_nproj),
            label_cell("Crop left:", self.spin_crop["left"]), label_cell("Crop right:", self.spin_crop["right"]),
            label_cell("Ratio:", self.spin_ratio)])

        self.set_groups([
            make_group("Rotation stage control", [
                [btn[ALIGN_ANGLES[0]], btn[ALIGN_ANGLES[1]]],
                [self.btn_stop, label_cell("Position:", self.lbl_pos)]]),
            make_group("Alignment", [
                [self.btn_align, self.chk_auto, None],
                [self.lbl_roll, self.lbl_tilt, self.lbl_gap]]),
            make_group("Parameters", [params[:3], params[3:]]),
        ])

    def activate(self):
        super().activate()
        # Nothing is draggable in this tab
        self.viewer.set_drag_blocked(True)
        self.set_status("Live - put a dense sphere in the field of view and click 'Align'")

    def deactivate(self):
        super().deactivate()
        self.viewer.set_drag_blocked(False)

    def back_to_live(self):
        self.viewer.back_to_live()
        if self.active:
            self.set_status("Live")

    def _on_accumulated(self, img, first):
        if self.active:
            self.viewer.show_accumulated(img, first)

    def _on_result(self, result, title):
        self.lbl_roll.setText(f"Roll: {result['roll']:.4f} deg")
        self.lbl_tilt.setText(f"Tilt: {result['tilt']:.4f} deg")
        self.lbl_gap.setText(f"Max diff: {result['gap']:.2f} px")
        if self.active:
            self.viewer.show_result_plot(
                *result["points"], *result["curve"],
                f"{title} - Roll: {result['roll']:.4f}; Tilt: {result['tilt']:.4f} (degree); "
                f"Max diff: {result['gap']:.2f} px ({result['method']} fit)")
        self._last_result_text = (f"{title}: roll {result['roll']:.4f} deg, tilt {result['tilt']:.4f} deg, "
                                  f"maximum y-difference {result['gap']:.2f} px ({result['method']} fit)")
        self.set_status(self._last_result_text)

    def _scan(self, camera, cam_prefix, n_proj, title):
        """Scan 0-360 deg with continuous rotation, capturing the latest frame at each angle."""
        rot = self.hw.rot_stage
        caput(cam_prefix + "ImageMode", 2, wait=True)
        caput(cam_prefix + "TriggerMode", 0, wait=True)
        exposure_time = float(caget(cam_prefix + "AcquireTime_RBV"))
        rot.set_velocity(ALIGN_MAX_VELOCITY)
        rot.move_to_position(-ALIGN_LEAD)
        list_angle = np.linspace(0.0, 360.0, n_proj)
        scan_velocity = min(360.0 / (exposure_time * n_proj), ALIGN_MAX_VELOCITY)
        rot.set_velocity(scan_velocity)
        print(f"\n{title}: {n_proj} projections, exposure {exposure_time} s, velocity {scan_velocity:.3f} deg/s")
        acc = {"min": None}

        def capture(index, angle):
            frame = camera.latest()[0]
            if frame is None:
                raise RuntimeError("No image from the camera! Is it acquiring?")
            frame = frame.copy()
            # Minimum over the captured projections: shows the trajectory of the dense (dark) sphere
            acc["min"] = frame.copy() if acc["min"] is None else np.minimum(acc["min"], frame)
            self.sigAccumulated.emit(acc["min"].copy(), index == 0)
            return frame
        return np.asarray(rot.move_between_positions_with_triggering(ALIGN_LEAD, 0.0, 360.0, list_angle, capture))

    def _align(self):
        if self.hw.busy:
            return
        camera = self.hw.camera
        cam_info = self.main.camera_info
        n_proj = self.spin_nproj.value()
        crop = tuple(self.spin_crop[k].value() for k in ("top", "bottom", "left", "right"))
        method = "ellipse"  # falls back to a linear fit automatically if the ellipse fit is not suitable
        ratio = self.spin_ratio.value()
        auto = self.chk_auto.isChecked()
        rot = self.hw.rot_stage
        error = {}
        self.viewer.back_to_live()
        print("\n******************************************************************************************\n")
        print(" Find the roll, tilt of the rotation axis vs a detector and perform tomography alignment\n")
        print("******************************************************************************************\n")

        def scan_and_calculate(title):
            proj = self._scan(camera, cam_info["cam"], n_proj, title)
            result = calculate_roll_tilt(proj, crop, method, ratio)
            self.sigResult.emit(result, title)
            return result

        def sequence():
            if caget(FRONT_END_SHUTTER_STATUS) != 1:
                raise RuntimeError("Front end shutter is closed!!!")
            shutter_was_open = caget(PHOTON_SHUTTER_STATUS) == 1
            start_velocity, start_position = rot.get_velocity(), rot.get_position()
            try:
                if not shutter_was_open:
                    caput(PHOTON_SHUTTER_OPEN_CMD, 1, wait=True)
                    time.sleep(4)
                    if caget(PHOTON_SHUTTER_STATUS) != 1:
                        raise RuntimeError("Can't open photon shutter!!!")
                result = scan_and_calculate("Alignment scan")
                if auto:
                    if result["gap"] > ALIGN_GAP_THRESHOLD:
                        print(f"\nPixel gap is {result['gap']:.2f}. Perform correction....\n")
                        current_cam_rot = float(caget(cam_info["cam_rot"]))
                        caput(cam_info["cam_rot"], current_cam_rot - result["roll"], wait=True, timeout=600)
                        print(f"Camera rotation: {current_cam_rot:.4f} -> {current_cam_rot - result['roll']:.4f}")
                        current_pitch = float(caget(SAMPLE_TOWER_PITCH))

                        new_pitch = current_pitch + cam_info["pitch_sign"] * result["tilt"]
                        caput(SAMPLE_TOWER_PITCH, new_pitch, wait=True, timeout=600)
                        print(f"Sample tower pitch: {current_pitch:.4f} -> {new_pitch:.4f}")
                        
                        print("Done correction! Scan again to check the results....\n")
                        scan_and_calculate("Check scan after correction")
                    else:
                        print(f"\nPixel gap is {result['gap']:.2f} <= {ALIGN_GAP_THRESHOLD}, no correction needed.\n")
            except Exception as e:
                error["exc"] = e
                raise
            finally:
                if not shutter_was_open:
                    caput(PHOTON_SHUTTER_CLOSE_CMD, 1, wait=True)
                rot.set_velocity(start_velocity)
                rot.move_to_position(start_position)

        def done(success):
            if success and self._last_result_text:
                self.set_status(self._last_result_text)
            if not success and "exc" in error:
                QtWidgets.QMessageBox.critical(self, "Tomography alignment failed", str(error["exc"]))
        self._last_result_text = ""
        self.hw.run_task("Tomography alignment", sequence, done)


class MainWindow(QtWidgets.QMainWindow):
    """Top: camera / pixel size selection and the shared image viewer. Bottom: tabs with controls."""
    def __init__(self, hw):
        super().__init__()
        self.hw = hw
        self._last_count = 0
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        width = min(int(screen.width() * 0.8), MAX_WINDOW_SIZE[0])
        height = min(int(screen.height() * 0.8), MAX_WINDOW_SIZE[1])
        self.setGeometry(screen.x() + (screen.width() - width) // 2,
                         screen.y() + (screen.height() - height) // 2, width, height)

        # Shared settings bar
        self.combo_camera = QtWidgets.QComboBox()
        self.combo_camera.addItems(list(CAMERAS))
        self.combo_camera.currentTextChanged.connect(self._on_camera_changed)
        self.combo_pixel = QtWidgets.QComboBox()
        self._fill_pixel_sizes(self.combo_camera.currentText())
        self.combo_pixel.currentIndexChanged.connect(self._on_pixel_size_changed)

        self.viewer = ImageViewer()
        self.lbl_status = QtWidgets.QLabel("Live")

        # Shared image controls
        self.spin_opacity = QtWidgets.QSpinBox()
        self.spin_opacity.setRange(0, 100)
        self.spin_opacity.setValue(50)
        self.spin_opacity.setSuffix(" %")
        self.spin_opacity.valueChanged.connect(self.viewer.set_overlay_opacity)
        self.btn_live = QtWidgets.QPushButton("Back to live")
        self.btn_live.clicked.connect(lambda: self._current_tab.back_to_live())
        self.btn_levels = QtWidgets.QPushButton("Auto levels")
        self.btn_levels.clicked.connect(self.viewer.auto_levels)
        self.btn_reset_contrast = QtWidgets.QPushButton("Reset")
        self.btn_reset_contrast.setToolTip("Full min/max contrast and zoom out to the full image")
        self.btn_reset_contrast.clicked.connect(self.viewer.reset_contrast)
        self.btn_shutter = QtWidgets.QPushButton("Open shutter")
        self.btn_shutter.clicked.connect(hw.toggle_shutter)

        top = QtWidgets.QHBoxLayout()
        top.setSpacing(LAYOUT_SPACING)
        cells = [label_cell("Camera:", self.combo_camera), label_cell("Pixel size:", self.combo_pixel),
                 label_cell("Overlay opacity:", self.spin_opacity), self.btn_live, self.btn_levels,
                 self.btn_reset_contrast, self.btn_shutter]
        # Equal width cells that fill the whole row
        cell_width = max(c.sizeHint().width() for c in cells)
        for c in cells:
            c.setMinimumWidth(cell_width)
            c.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
            top.addWidget(c, stretch=1)

        self.tab_list = [AxisCenteringTab(self), SampleCenteringTab(self), TomoAlignmentTab(self)]
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.tab_list[0], "Centering Rotation Axis")
        self.tabs.addTab(self.tab_list[1], "Centering Sample")
        self.tabs.addTab(self.tab_list[2], "Tomography alignment")
        # Tabs only hold the control groups: keep their natural height, give the rest to the viewer
        self.tabs.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        self.viewer.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                                  QtWidgets.QSizePolicy.Policy.Expanding)
        self.viewer.setMinimumHeight(200)
        self._current_tab = None
        self.tabs.currentChanged.connect(self._on_tab_changed)

        central = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(central)
        vbox.addLayout(top)
        vbox.addWidget(self.viewer, stretch=1)
        vbox.addWidget(self.tabs)
        vbox.addWidget(self.lbl_status)
        self.setCentralWidget(central)

        hw.sigMessage.connect(self.set_status)
        hw.sigShutter.connect(self._on_shutter_status)
        hw.sigBusy.connect(self._on_busy)
        self._update_title()
        self._on_tab_changed(self.tabs.currentIndex())
        hw.start()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._update_live)
        self.timer.start(int(1000 / max(args.fps, 0.1)))

    @property
    def pixel_size(self):
        return float(self.combo_pixel.currentData())

    @property
    def camera_info(self):
        return CAMERAS[self.combo_camera.currentText()]

    def set_status(self, text):
        self.lbl_status.setText(text)

    def _on_busy(self, busy):
        self.combo_camera.setEnabled(not busy)
        self.btn_shutter.setEnabled(not busy)

    def _on_shutter_status(self, is_open):
        if is_open:
            self.btn_shutter.setText("Close shutter")
            self.btn_shutter.setStyleSheet("background-color: limegreen;")
        else:
            self.btn_shutter.setText("Open shutter")
            self.btn_shutter.setStyleSheet("background-color: red;")

    def _update_title(self):
        self.setWindowTitle(f"Tomo setup - {self.combo_camera.currentText()}")

    def _on_tab_changed(self, index):
        if self._current_tab is not None:
            self._current_tab.deactivate()
        self._current_tab = self.tabs.widget(index)
        self._current_tab.activate()
        self._last_count = 0  # show the latest frame immediately

    def _fill_pixel_sizes(self, camera_name):
        self.combo_pixel.clear()
        for size in CAMERAS[camera_name]["pixel_sizes"]:
            self.combo_pixel.addItem(f"{size:g} micron", size)

    def _on_pixel_size_changed(self, index):
        if index < 0:  # combo cleared while switching camera
            return
        for tab in self.tab_list:
            tab.on_pixel_size_changed()

    def _on_camera_changed(self, name):
        if self.hw.busy:
            return
        print(f"Switch camera to {name} ({CAMERAS[name]['pva']})")
        self._current_tab.back_to_live()
        self.hw.set_camera(Camera(CAMERAS[name]["pva"]))
        self._fill_pixel_sizes(name)
        self.viewer.reset_display()
        self._last_count = 0
        self._update_title()
        self.set_status(f"Camera: {name}")

    def _update_live(self):
        frame, count = self.hw.camera.latest()
        if frame is None or count == self._last_count:
            return
        self._last_count = count
        self.viewer.show_live_frame(frame)

    def closeEvent(self, event):
        self.timer.stop()
        if self.hw.busy:
            print("Closing while a task is running: the motor move started by that task is not stopped.")
        self.hw.close()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication(sys.argv)
    hw = Hardware(Camera(next(iter(CAMERAS.values()))["pva"]), RotationStage(ROTATION_STAGE_PREFIX))
    win = MainWindow(hw)

    # Ctrl+C in the terminal: close the window (runs the normal cleanup) and quit
    def on_sigint(*_):
        print("\nCtrl+C pressed, closing the GUI ...")
        win.close()
        app.quit()
    signal.signal(signal.SIGINT, on_sigint)
    # The Qt event loop blocks Python signal handling; wake the interpreter regularly so Ctrl+C is seen
    sigint_timer = QtCore.QTimer()
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start(200)

    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
