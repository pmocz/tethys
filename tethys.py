import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
import matplotlib.pyplot as plt
import time
import os
import argparse

"""
Tethys: A simple Smoothed Particle Hydrodynamics code in JAX

Philip Mocz (2025), @pmocz
Flatiron Institute

Solves the compressible Euler equations with an isothermal equation of state (c_sound=1)

Example Usage:

python tethys.py --res 2
python tethys.py --res 1 --show

"""


# command line input:
parser = argparse.ArgumentParser(description="Tethys: differentiable SPH")
parser.add_argument("--res", type=int, default=1, help="Resolution boost")
parser.add_argument("--show", action="store_true", help="Show live plots during run")
args = parser.parse_args()

# Enable for double precision
# jax.config.update("jax_enable_x64", True)


def main():
    """Main physics simulation: SPH solver in JAX."""

    n_lin = 64 * args.res
    N = n_lin * n_lin
    boxsize = 1.0
    gamma = 5.0 / 3.0
    courant_fac = 0.4
    rho0 = gamma**2 / (4.0 * jnp.pi)
    Pgas0 = gamma / (4.0 * jnp.pi)
    m_tot = rho0 * boxsize**2
    h = jnp.sqrt(2.0) / n_lin
    m = m_tot / N
    t = 0.0
    t_end = 0.5
    dt = courant_fac * h

    # Initial conditions (grid)
    t = 0.0
    dx = boxsize / n_lin
    x_lin = jnp.linspace(0.5 * dx, boxsize - 0.5 * dx, n_lin)
    X, Y = jnp.meshgrid(x_lin, x_lin, indexing="ij")
    x = X.reshape((N, 1))
    y = Y.reshape((N, 1))
    vx = -jnp.sin(2.0 * jnp.pi * y)
    vy = jnp.sin(2.0 * jnp.pi * x)
    # vx = -jnp.cos(2.0 * jnp.pi * x) * jnp.sin(2.0 * jnp.pi * y)
    # vy =  jnp.sin(2.0 * jnp.pi * x) * jnp.cos(2.0 * jnp.pi * y)

    # magnetic field IC
    # Az = np.cos(4 * np.pi * X) / (4 * np.pi * np.sqrt(4 * np.pi)) + np.cos(2 * np.pi * Y) / (2 * np.pi * np.sqrt(4 * np.pi))

    # Gaussian kernel (2D)
    def kernel(dx, dy, h):
        r = jnp.sqrt(dx**2 + dy**2)
        w = (1.0 / (h * jnp.sqrt(jnp.pi))) ** 2 * jnp.exp(-(r**2) / h**2)
        return w

    def grad_kernel(dx, dy, h):
        r = jnp.sqrt(dx**2 + dy**2)
        n = -2.0 * jnp.exp(-(r**2) / h**2) / h**4 / jnp.pi
        wx = n * dx
        wy = n * dy
        return wx, wy

    def get_pairwise_separations(x, y):
        dx = x - x.T
        dy = y - y.T
        # periodic domain
        dx = jnp.where(dx <= -0.5 * boxsize, dx + boxsize, dx)
        dy = jnp.where(dy <= -0.5 * boxsize, dy + boxsize, dy)
        dx = jnp.where(dx > 0.5 * boxsize, dx - boxsize, dx)
        dy = jnp.where(dy > 0.5 * boxsize, dy - boxsize, dy)
        return dx, dy

    def get_density(dx, dy, m, h):
        rho = m * jnp.sum(kernel(dx, dy, h), axis=1, keepdims=True)
        return rho

    def get_acc(x, y, vx, vy, rho, m, h, dx, dy):
        P = rho
        dWx, dWy = grad_kernel(dx, dy, h)
        # Pressure and viscosity
        vdiff_dot_dr = (vx - vx.T) * dx + (vy - vy.T) * dy
        norm = jnp.sqrt(dx**2 + dy**2)
        norm = norm + (norm == 0)
        vdiff_dot_dr /= norm
        signal_speed = 1.0 + jnp.abs(vdiff_dot_dr)
        avisc = -0.5 * rho * signal_speed * vdiff_dot_dr * (vdiff_dot_dr < 0)
        P = P + avisc
        ax = -m * jnp.sum((P / rho**2 + P.T / rho.T**2) * dWx, axis=1, keepdims=True)
        ay = -m * jnp.sum((P / rho**2 + P.T / rho.T**2) * dWy, axis=1, keepdims=True)
        return ax, ay

    def get_grid_separations(X, Y, x, y):
        rix = X.reshape((N, 1))
        riy = Y.reshape((N, 1))
        dx = rix - x.T
        dy = riy - y.T
        # periodic domain
        dx = jnp.where(dx <= -0.5 * boxsize, dx + boxsize, dx)
        dy = jnp.where(dy <= -0.5 * boxsize, dy + boxsize, dy)
        dx = jnp.where(dx > 0.5 * boxsize, dx - boxsize, dx)
        dy = jnp.where(dy > 0.5 * boxsize, dy - boxsize, dy)
        return dx, dy

    # Prep figure
    if args.show:
        plt.figure(figsize=(4, 4), dpi=100)
        cmap = plt.cm.bwr
        cmap.set_bad("LightGray")

    time_start = time.time()
    while t < t_end:
        dt = 0.3 * h

        # (1/2) kick
        dx_, dy_ = get_pairwise_separations(x, y)
        rho = get_density(dx_, dy_, m, h)
        ax, ay = get_acc(x, y, vx, vy, rho, m, h, dx_, dy_)
        vx = vx + ax * (dt / 2.0)
        vy = vy + ay * (dt / 2.0)

        # drift
        x = x + vx * dt
        y = y + vy * dt
        x = jnp.mod(x, boxsize)
        y = jnp.mod(y, boxsize)

        # (1/2) kick
        dx_, dy_ = get_pairwise_separations(x, y)
        rho = get_density(dx_, dy_, m, h)
        ax, ay = get_acc(x, y, vx, vy, rho, m, h, dx_, dy_)
        vx = vx + ax * (dt / 2.0)
        vy = vy + ay * (dt / 2.0)

        # update time
        t += dt
        print(float(t))

        # plot in real time
        if args.show:
            plt.cla()
            # plt.scatter(x, y, c=rho, cmap=cmap, s=16, alpha=1)
            dx_, dy_ = get_grid_separations(X, Y, x, y)
            rho_grid = get_density(dx_, dy_, m, h).reshape((n_lin, n_lin))
            plt.imshow(rho_grid, cmap=cmap)
            plt.clim(0.06, 0.5)
            ax = plt.gca()
            # ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            ax.set_aspect("equal")
            plt.pause(0.001)

    time_end = time.time()
    print("Total runtime: ", time_end - time_start, " seconds")

    # Save figure
    if args.show:
        plt.savefig("sph.png", dpi=240)
        plt.show()

    print("Simulation complete.")


if __name__ == "__main__":
    main()
