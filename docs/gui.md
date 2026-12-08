# Running plans from the GUI

The **HEX Data Acquisition** GUI generates a form for each beamline plan,
shows live detector images, and tracks every plan you run. It can run plans in
two ways:

- **In-process (local) mode** — the default. The GUI starts an IPython session
  on the [collection profile](profile.md) and attaches itself to it. Plans run
  in that session's RunEngine, exactly as if you had typed `RE(plan(...))` at
  the prompt.
- **Queue Server mode** — the GUI connects to a Bluesky Queue Server over HTTP
  and *submits* plans to its queue instead of running them itself.

## Starting the GUI

```bash
pixi run hex-gui          # in-process mode, real hardware
pixi run hex-gui-mock     # in-process mode, simulated devices
```

The `hex-gui` task runs `python -m hextools.gui`, which accepts these options:

| Option                    | Meaning                                                                                  |
| ------------------------- | ---------------------------------------------------------------------------------------- |
| `--mock`                  | Use simulated devices (sets `HEXTOOLS_RUNNING_IN_CI=YES`).                               |
| `--profile NAME`          | Profile to load in in-process mode (default `collection`).                               |
| `--queueserver-uri URI`   | Run in Queue Server mode against the HTTP server at `URI` (e.g. `http://localhost:60610`). |
| `--history-file PATH`     | JSON file to save plan history to, and reload it from on startup. Also settable with `HEXTOOLS_PLAN_HISTORY_FILE`. |
| `--queue-file PATH`       | JSON file to save the plan queue to, and reload it from on startup. Also settable with `HEXTOOLS_PLAN_QUEUE_FILE`. |

In in-process mode the terminal you started the GUI from becomes a normal
IPython prompt connected to the same session. You can keep typing commands
there while the GUI is open; plans run from the GUI are echoed in the terminal
with a `[GUI]` prefix and added to the IPython history, so you can recall and
edit them with the up arrow.

## Window layout

![The Tomography tab of the HEX GUI](_static/screenshots/gui_tomography.png)

The window has four areas:

1. **Top row** — always visible, whichever tab is selected.
2. **Tabs on the left edge** — one per technique, plus tabs for devices,
   execution, logs and history.
3. **Progress bars at the bottom** — one bar per device the RunEngine is
   waiting on (e.g. a motor moving, a detector acquiring).
4. **Status bar** — the RunEngine state (`Idle`, `Running`, `Paused`).

### Top row

| Panel              | What it does                                                                                                                                                    |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Weather**        | Current conditions at the beamline.                                                                                                                             |
| **Proposal Info**  | The active proposal, cycle, title, type and PI. **Change Proposal…** switches proposals (see below).                                                             |
| **Plan Execution** | Pause (deferred or immediate), Resume, Stop, Abort and Halt the running plan. These do the same as `Ctrl+C` and `RE.resume()` etc. at the prompt.               |
| **Queue**          | **Start** runs the queued plans, front first. **Stop** lets the running plan finish, then stops the queue; press it again (**Cancel Stop**) to keep going. **Clear** empties the queue. With **Auto-start**, plans run as they are added, whenever the RunEngine is idle. Hover the count to list the queued plans. |
| **Plan Status**    | The running plan, its scan ID(s), and the last step it reported. When a plan runs another plan internally (e.g. a step scan running flyscans), both are shown. |
| **Shutters**       | One button per shutter: green when open, red when closed. Click to toggle; both controls are disabled until that action finishes, and whenever the RunEngine is busy or paused. |

Shutter controls wait for actual completion; manual button actions skip the
extra settling sleep, while acquisition plans retain their settling delays.
Both shutter status waits currently use ophyd-async's `DEFAULT_TIMEOUT`
(10 seconds in the locked version); the profile does not override it to 60 seconds.
This is not a measured hardware timing guarantee for the slow photon shutter.
After a pause, use the execution controls to resume or abort before actuating
another shutter. Errors are reported and controls become available when the
RunEngine returns to idle.

The generic plan forms follow each plan's signature and defaults. Slit
readback-prefilled targets (operator item 5), a specialized **Two theta** label
(item 9) are deferred pending a generic solution. Slit targets remain blank
until entered; the tilt argument is labelled **Theta**.
For item 11, `edxd_scan` and `edxd_custom_pos_list_grid` now default
`save_as_tiff=True`, so **Save as TIFF** starts checked automatically.
This also applies to Python calls that omit the argument; pass
`save_as_tiff=False` (or uncheck the box) to select HDF5.
There are no device-specific overrides in `QtPlanFormWidget`.

### Menus

- **File → Change Proposal…** — same as the button in the Proposal Info panel.
- **File → Save Plan History As…** — export the History tab to a JSON file.
- **Settings → Dark Mode** — switch between the dark and light themes. The
  choice is remembered.
- **Help → About** — Python and package versions.

## Technique tabs

### Beamline

![The Beamline tab](_static/screenshots/gui_beamline.png)

Live views of the visible-light cameras (sample camera, F-hutch camera,
diamond window and fluorescence screen cameras), and plans to move motors,
change the beam mode and change the energy. The **Change Beam Mode** tab shows
the current mode; pick a new one from the drop-down, then press **Move**.

### Tomography

Live views of the four Kinetix detectors, including a **Dual Cam** view that
shows two detectors side by side, and the tomography plans: **Flyscan**,
**1D Step**, **2D Step**, **Radiography** and **Alignment**.

The plans use the detector(s) of the selected detector view, so their forms
have no detector field: select **Dual Cam** to run a plan with both of its
detectors. **Alignment** takes a single detector, so it refuses **Dual Cam**.

### EDXD

![The EDXD tab](_static/screenshots/gui_edxd.png)

The GeRM detector's spectra and the energy-dispersive plans (2θ tilt,
calibration, scan, grid scan, custom position list, count and test pulse
configuration).

GeRM's stats-data lifecycle enables `stats1.enable_callbacks` and
`stats1.compute_statistics` before acquiring, even if IOC Autosave restored
them disabled. This applies to direct detector triggers as well as EDXD plans
and does not change the detector's file format or data keys.

By default, 1D/grid/custom-grid scans restore their **pre-scan** motor positions
on success, failure and RunEngine abort, not the first scan point.
`reset_position=False` (or `reset_positions=False` for the custom grid) opts out.
Calibration restores its initial sample-tower Z1 position and velocity.
Pausing leaves a scan at its interrupted position until resumed or terminated;
intentional moves such as the 2θ tilt are not scans and retain their targets.
RunEngine **Halt** deliberately bypasses plan cleanup and cannot promise a
position reset. A failed/disconnected motor can also prevent restoration; such
errors are not suppressed.

### XRD

The live Perkin Elmer area detector image, and the XRD plans, which use the
selected detector view's detector, as on the Tomography tab.

### Detector viewers

Each detector view shows the detector's live image stream (an NTNDArray over
PV Access). Use **Start** and **Stop** to acquire outside of a plan, and the
**Settings** menu to adjust the viewer. The indicator next to the PV prefix
shows whether the viewer is receiving images.

**Pop Out** (at the right of the detector tabs) opens the selected view in its
own window, which keeps updating whichever tab you switch to, e.g. to watch
the tomography or XRD detector while adjusting slits on the Beamline tab.
Close the window to return the view to its tab.

## Running a plan

![A plan form](_static/screenshots/gui_plan_form.png)

Each plan tab is a form built from the plan's signature:

- **Numbers, text and checkboxes** for the plan's scalar parameters. Required
  fields show `required`; optional fields are pre-filled with the plan's default
  value, or show `optional` if the default is empty.
- **Drop-down lists** for parameters with a fixed set of values (e.g. beam mode).
- **Device selectors** for parameters that take a device. Only devices of the
  right type that exist in the session are offered. A parameter that takes a
  *list* of devices (like **Detectors** above) has a **+** button to add more
  rows.
- Comma-separated text for list parameters such as positions.

Supporting devices that the plan finds on its own (the PandA, rotation stage,
shutters, ...) are not shown on the form.

Hover over a field's label to see the description from the plan's
documentation.

Press **Run Now**. The GUI checks the inputs, then runs the plan. If an input
is invalid, or the plan fails, a message explains why. While the plan runs, the
top row, the progress bars and the **Plan Execution** tab update live.

Press **Add to Queue** instead to add the plan to the back of the queue, and
run it from the **Queue** controls in the top row. While the queue is running,
**Run Now** is disabled, so plans only run in queue order. A queued plan that
fails, or is aborted or halted, goes back to the front of the queue and stops
it, as with the Bluesky Queue Server. The queue is kept across sessions; see
`--queue-file`.

## Following a plan

### Plan Execution

![The Plan Execution tab during a scan](_static/screenshots/gui_plan_execution.png)

Shows the command for the current plan and three sub-tabs:

- **Progress** — what the best-effort callback would plot for each run,
  streamed live from Tiled: a table of each data stream (tabs appear when a run
  has several) and live plots, with peak statistics in `peaks` once the run
  ends. Only shown when the GUI has a Tiled client.
- **Debug** — every step the RunEngine takes, color-coded by level.
- **Scan Browser** — search past runs in Tiled by type and date, inspect their
  metadata, and run actions on them (for example, analysing an alignment scan).

### Log

![The Log tab](_static/screenshots/gui_log.png)

A plain-language account of what each plan did ("Moving SimMotor 'sim_x' to
0.5 and waiting for it to arrive…"), plus any warnings (e.g. a pause) and
errors.

### History

![The History tab](_static/screenshots/gui_history.png)

Every plan run in this session, from the GUI or the terminal: start and stop
times, the plan and its arguments, whether it succeeded, and its scan IDs and
uids. Select a row and press **Re-run Selected Plan** to run it again with the
same arguments, **Add to Queue** to queue it, or **Edit and Re-run…** to open
the plan's form filled in with them, change what you need, and press **Run Now**
or **Add to Queue**. Use `--history-file` to
keep the history across sessions.

Double-click a row to open its **Plan Summary**: how the plan ended and when,
the plan's description, every parameter with the value it ran with (defaults in
italics) and its description, a table of every run's scan ID and uid, and the
traceback if it failed.

### Queue

On the left, pick any plan from the dropdown and fill in its form below, then
press **Add to Queue** (or **Run Now**, while the queue isn't running).

On the right, the plans waiting to run, front first, with the plan running from the queue on
top. Select a queued plan to **Move Up** or **Move Down** the queue, **Remove**
it, or **Edit…** it: its form opens filled in with its arguments, and **Save**
puts the changes back in its place in the queue. Double-clicking a plan edits it
too. Start and stop the queue from the **Queue** controls in the top row.

### Available Devices

![The Available Devices tab](_static/screenshots/gui_available_devices.png)

Every device in the session, its type, and whether it is connected. Aliases of
the same device (e.g. `monochromator`, `dclm` and `mono`) are listed together.

## Changing the proposal

Click **Change Proposal…** (or **File → Change Proposal…**). The dialog lists
the beamline's proposals for the current cycle; tick **Commissioning** to list
commissioning proposals instead, or type a number that isn't listed. The
proposal's title, type and PI are shown so you can check it is the right one.
Enter your BNL username and password and press **OK**. The switch runs
NSLS-II's `sync-experiment`, which checks that you are on the proposal; if it
refuses, the reason is shown.

In mock mode any username and password are accepted.
