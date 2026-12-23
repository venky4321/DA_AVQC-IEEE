import traceback
with open("_guitest.txt", "w") as f:
    try:
        import gui
        app = gui.App()
        app.update()
        app._reload_results()
        n = len(app._items)
        app.res_list.selection_set(0); app._show_result()
        app.update()
        app.destroy()
        f.write(f"GUI OK, {n} result items\n")
    except Exception:
        f.write(traceback.format_exc())
