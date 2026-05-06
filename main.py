import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button
from matplotlib.animation import FuncAnimation
from matplotlib.backend_bases import MouseButton


def get_vel(a, b, c, d):
    poly = np.poly1d([a, b, c, d])
    return poly.deriv()


def hermite_cubic_interpolation(ax, xk, xk1, pk, pk1, m=(0, 0), color="b"):
    t = np.linspace(0, 1, 100)
    x = xk + t * (xk1 - xk)
    dx = xk1 - xk

    h00 = 2*t**3 - 3*t**2 + 1
    h10 = t**3 - 2*t**2 + t
    h01 = -2*t**3 + 3*t**2
    h11 = t**3 - t**2

    p = (
        h00 * pk +
        h10 * m[0] * dx +
        h01 * pk1 +
        h11 * m[1] * dx
    )

    a = 2 * pk + m[0] * dx - 2 * pk1 + m[1] * dx
    b = -3 * pk - 2 * m[0] * dx + 3 * pk1 - m[1] * dx
    c = m[0] * dx
    d = pk

    line, = ax.plot(x, p, color)

    u = np.full_like(t, dx)
    vely = get_vel(a, b, c, d)
    v = vely(t)
    accy = vely.deriv()
    av = accy(t)
    au = np.zeros_like(t)  # x is linear in t so second derivative is 0

    return x, p, u, v, au, av, line


def finite_difference(xn1, x0, x1, pn1, p0, p1, max_slope=5):
    m = 0.5 * (((p1 - p0) / (x1 - x0)) + ((p0 - pn1) / (x0 - xn1)))
    if abs(m) > max_slope:
        m = max_slope * (1 if m > 0 else -1)
    return m


def speed_calc(u, v):
    return np.sqrt(u**2 + v**2)


points_plotted = []
onclick_enabled = True

xc = np.array([])
yc = np.array([])
uc = np.array([])
vc = np.array([])
auc = np.array([])
avc = np.array([])

spline_lines  = []
point_artists = []

animation = None
marker    = None
quiver    = None


fig, ax = plt.subplots(figsize=(6, 6))
ax.set_autoscale_on(False)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
fig.subplots_adjust(bottom=0.22)

pos_label = fig.text(0.05, 0.15, "Position: —", fontsize=9)
vel_label = fig.text(0.35, 0.15, "Velocity:  —", fontsize=9)
acc_label = fig.text(0.65, 0.15, "Accel:     —", fontsize=9)


def animate(i):
    marker.set_data([xc[i]], [yc[i]])
    quiver.set_offsets([[xc[i], yc[i]]])
    quiver.set_UVC([uc[i]], [vc[i]])
    speed = speed_calc(uc[i], vc[i])
    accel = speed_calc(auc[i], avc[i])
    pos_label.set_text(f"Position: ({xc[i]:.2f}, {yc[i]:.2f})")
    vel_label.set_text(f"Velocity:  {speed:.4f}")
    acc_label.set_text(f"Accel:     {accel:.4f}")
    fig.canvas.draw_idle()


def leave_axes(event):
    global onclick_enabled
    onclick_enabled = False


def enter_axes(event):
    global onclick_enabled
    if event.y < 100:
        return
    onclick_enabled = True


def on_click(event):
    if event.button is MouseButton.LEFT and onclick_enabled and event.inaxes == ax:
        pt = (float(event.xdata), float(event.ydata))
        if pt not in points_plotted:
            artist, = ax.plot(pt[0], pt[1], 'r.', markersize=8)
            point_artists.append(artist)
            points_plotted.append(pt)
            fig.canvas.draw_idle()
        else:
            print("No duplicate points")


fig.canvas.mpl_connect('button_press_event', on_click)
fig.canvas.mpl_connect('axes_leave_event', leave_axes)
fig.canvas.mpl_connect('axes_enter_event', enter_axes)


def clear_splines():
    for line in spline_lines:
        line.remove()
    spline_lines.clear()


def stop_animation():
    global animation, marker, quiver
    if animation is not None:
        if animation.event_source is not None:
            animation.event_source.stop()
        animation = None
    if marker is not None:
        marker.remove()
        marker = None
    if quiver is not None:
        quiver.remove()
        quiver = None
    pos_label.set_text("Position: —")
    vel_label.set_text("Velocity:  —")
    acc_label.set_text("Accel:     —")


def generate_path(event):
    global xc, yc, uc, vc, auc, avc

    if len(points_plotted) < 2:
        print("Need at least 2 points.")
        return

    stop_animation()
    clear_splines()

    length = len(points_plotted)
    m = []

    for i, p in enumerate(points_plotted):
        if i == 0:
            m.append(0)
        elif i == length - 1:
            m.append(0)
        else:
            m.append(finite_difference(
                points_plotted[i-1][0], p[0], points_plotted[i+1][0],
                points_plotted[i-1][1], p[1], points_plotted[i+1][1]
            ))
        tag = " [Start]" if i == 0 else " [End]" if i == length - 1 else ""
        print(f"P{i}: ({p[0]:.2f}, {p[1]:.2f})  M{i}: {m[i]:.4f}{tag}")

    xs, ys, us, vs, aus, avs = [], [], [], [], [], []

    for i in range(1, length):
        x, y, u, v, au, av, line = hermite_cubic_interpolation(
            ax,
            points_plotted[i-1][0], points_plotted[i][0],
            points_plotted[i-1][1], points_plotted[i][1],
            m=(m[i-1], m[i])
        )
        spline_lines.append(line)
        if i == 1:
            xs.append(x);   ys.append(y)
            us.append(u);   vs.append(v)
            aus.append(au); avs.append(av)
        else:
            xs.append(x[1:]);    ys.append(y[1:])
            us.append(u[1:]);    vs.append(v[1:])
            aus.append(au[1:]); avs.append(av[1:])

    xc = np.concatenate(xs)
    yc = np.concatenate(ys)
    uc = np.concatenate(us)
    vc = np.concatenate(vs)
    auc = np.concatenate(aus)
    avc = np.concatenate(avs)

    # Enable Run
    btn_run.set_active(True)
    btn_run.label.set_color("black")
    fig.canvas.draw_idle()


def run_animation(event):
    global animation, marker, quiver

    if xc.size == 0:
        return

    stop_animation()

    marker, = ax.plot(xc[0], yc[0], 'gs', markersize=12)
    quiver = ax.quiver(
        [xc[0]], [yc[0]], [uc[0]], [vc[0]],
        color='r', scale=10, scale_units='xy', angles='xy'
    )

    animation = FuncAnimation(fig, animate, frames=len(xc),
                              interval=50, repeat=False)
    fig.canvas.draw_idle()


def clear_all(event):
    global points_plotted

    stop_animation()
    clear_splines()

    for artist in point_artists:
        artist.remove()
    point_artists.clear()
    points_plotted.clear()

    # Disable Run again
    btn_run.set_active(False)
    btn_run.label.set_color("grey")

    fig.canvas.draw_idle()


ax_clear    = fig.add_axes([0.10, 0.05, 0.20, 0.07])
ax_generate = fig.add_axes([0.40, 0.05, 0.20, 0.07])
ax_run      = fig.add_axes([0.70, 0.05, 0.20, 0.07])

btn_clear    = Button(ax_clear,    'Clear')
btn_generate = Button(ax_generate, 'Generate')
btn_run      = Button(ax_run,      'Run')

btn_run.set_active(False)
btn_run.label.set_color("grey")

btn_clear.on_clicked(clear_all)
btn_generate.on_clicked(generate_path)
btn_run.on_clicked(run_animation)


plt.show()