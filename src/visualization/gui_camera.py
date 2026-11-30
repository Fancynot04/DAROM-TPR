"""Track the controlled J2 vehicle in the SUMO GUI."""


def update_gui_camera(conn):
    views = conn.gui.getIDList()
    if views and "ego" in conn.vehicle.getIDList():
        view = views[0]
        if conn.gui.getTrackedVehicle(view) != "ego":
            conn.gui.trackVehicle(view, "ego")
