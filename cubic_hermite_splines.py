import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import time

# https://en.wikipedia.org/wiki/Cubic_Hermite_spline
#* p(t) = (2t^3 - 3t^2 + 1)p0 + (t^3 - 2t^2 + t)m0 + (-2t^3 + 3t^2)p1 + (t^3 - t^2)m1

def get_vel(a, b, c, d):
    poly = np.poly1d([a, b, c, d])
    print(poly)

    der = poly.deriv()
    print(der)
    return der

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

    ax.plot(x, p, color)

    u = np.full_like(t, dx)
    vely = get_vel(a, b, c, d)
    v = vely(t)

    return a, b, c, d, x, p, u, v

def finite_difference(xn1, x0, x1, pn1, p0, p1, max=5):

    m = 0.5 * ( ((p1 - p0)/(x1 - x0)) + ((p0 - pn1)/(x0 - xn1))) 
    if abs(m) > max:
        s = 1
        if m < 0:
            s = -1
        m = max * s
    return m

def speed_calc(u, v):
    return np.sqrt(u**2 + v**2)

def animate(i):
    global xc, yc
    marker.set_data([xc[i]], [yc[i]])

    quiver.set_offsets([xc[i], yc[i]])
    quiver.set_UVC([uc[i]], [vc[i]])

    speed = speed_calc(uc[i], vc[i])

    pos_label.set_text(f"Position: ({xc[i]:.2f}, {yc[i]:.2f})")
    vel_label.set_text(f"Velocity: {speed:.4f}")
    fig.canvas.draw()

xc = []
yc = []
uc = []
vc = []

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(1,1))
    ax.set_autoscale_on(False)

    fig.set_figwidth(6)
    fig.set_figheight(6)

    p1 = (0.1, 0.6)
    p2 = (0.55, 0.6)
    p3 = (0.6, 0.2)
    m1 = 0
    m2 = finite_difference(p1[0], p2[0], p3[0], p1[1], p2[1], p3[1])
    m3 = 0

    points = [p1, p2, p3]

    for p in points:
        ax.plot(p[0], p[1], 'r.')
    
    a1, b1, c1, d1, x1, y1, velx1, vely1 = hermite_cubic_interpolation(ax, p1[0], p2[0], p1[1], p2[1], m=(m1, m2))
    der1 = get_vel(a1, b1, c1, d1)

    a2, b2, c2, d2, x2, y2, velx2, vely2 = hermite_cubic_interpolation(ax, p2[0], p3[0], p2[1], p3[1], m=(m2, m3))
    der2 = get_vel(a2, b2, c2, d2)

    xc = np.concatenate([x1, x2[1:]])
    yc = np.concatenate([y1, y2[1:]])
    uc = np.concatenate([velx1, velx2[1:]])
    vc = np.concatenate([vely1, vely2[1:]])


    marker, = ax.plot(p1[0], p1[1], 'gs', markersize=12)
    quiver = ax.quiver([p1[0]], [p1[1]], [uc[0]], [vc[0]], color='r')

    ani = FuncAnimation(fig, animate, frames=len(xc), interval=50)

    pos_label = plt.text(0, 1.05, "Position: (x, y)")
    vel_label = plt.text(.4, 1.05, f"Velocity: {speed_calc(uc[0], vc[0])}")

    plt.show()