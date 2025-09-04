import matplotlib.pyplot as plt
import numpy as np

"""
Simple Finite Volume Isothermal Solver
Philip Mocz 2025, @PMocz

"""

R = -1  # right
L = 1  # left
aX = 1  # x-axis
aY = 0  # y-axis


def get_conserved(rho, vx, vy, vol):
    Mass = rho * vol
    Momx = rho * vx * vol
    Momy = rho * vy * vol
    return Mass, Momx, Momy


def get_primitive(Mass, Momx, Momy, vol):
    rho = Mass / vol
    vx = Momx / rho / vol
    vy = Momy / rho / vol
    return rho, vx, vy


def get_gradient(f, dx):
    f_dx = (np.roll(f, R, axis=aX) - np.roll(f, L, axis=aX)) / (2 * dx)
    f_dy = (np.roll(f, R, axis=aY) - np.roll(f, L, axis=aY)) / (2 * dx)
    return f_dx, f_dy


def extrap_to_face(f, f_dx, f_dy, dx):
    f_XL = f - f_dx * dx / 2
    f_XL = np.roll(f_XL, R, axis=aX)
    f_XR = f + f_dx * dx / 2
    f_YL = f - f_dy * dx / 2
    f_YL = np.roll(f_YL, R, axis=aY)
    f_YR = f + f_dy * dx / 2
    return f_XL, f_XR, f_YL, f_YR


def apply_fluxes(F, flux_F_X, flux_F_Y, dx, dt):
    # update solution
    F += -dt * dx * flux_F_X
    F += dt * dx * np.roll(flux_F_X, L, axis=aX)
    F += -dt * dx * flux_F_Y
    F += dt * dx * np.roll(flux_F_Y, L, axis=aY)
    return F


def get_flux(rho_L, rho_R, vx_L, vx_R, vy_L, vy_R):
    """
    Calculate fluxed between 2 states with local Lax-Friedrichs/Rusanov rule
    """

    # compute star (averaged) states
    rho_star = 0.5 * (rho_L + rho_R)
    momx_star = 0.5 * (rho_L * vx_L + rho_R * vx_R)
    momy_star = 0.5 * (rho_L * vy_L + rho_R * vy_R)

    P_star = rho_star

    # compute fluxes (local Lax-Friedrichs/Rusanov)
    flux_Mass = momx_star
    flux_Momx = momx_star**2 / rho_star + P_star
    flux_Momy = momx_star * momy_star / rho_star

    # find wavespeeds
    C_L = 1 + np.abs(vx_L)
    C_R = 1 + np.abs(vx_R)
    C = np.maximum(C_L, C_R)

    # add stabilizing diffusive term
    flux_Mass -= C * 0.5 * (rho_L - rho_R)
    flux_Momx -= C * 0.5 * (rho_L * vx_L - rho_R * vx_R)
    flux_Momy -= C * 0.5 * (rho_L * vy_L - rho_R * vy_R)

    return flux_Mass, flux_Momx, flux_Momy


def main():
    """Finite Volume simulation"""

    # Simulation parameters
    N = 64  # 128  # resolution
    courant_fac = 0.5  # Courant factor
    t = 0  # current time of the simulation
    t_end = 0.5  # time at which simulation ends
    Nout = 100  # number of frames to draw

    # Mesh
    Lbox = 1.0  # box size
    dx = Lbox / N
    vol = dx**2
    xlin = np.linspace(0.5 * dx, Lbox - 0.5 * dx, N)
    X, Y = np.meshgrid(xlin, xlin)

    # Generate Initial Conditions
    gamma = 5.0 / 3.0
    rho0 = gamma**2 / (4.0 * np.pi)
    Pgas0 = gamma / (4.0 * np.pi)
    rho = 0 * X + rho0
    vx = -np.sin(2.0 * np.pi * Y)
    vy = np.sin(2.0 * np.pi * X)

    # Get conserved variables
    Mass, Momx, Momy = get_conserved(rho, vx, vy, vol)

    # prep figure
    fig = plt.figure(figsize=(4, 4), dpi=100)
    cmap = plt.cm.bwr
    cmap.set_bad("LightGray")
    output_count = 1

    # Simulation Main Loop
    while t < t_end:
        # get Primitive variables
        rho, vx, vy = get_primitive(Mass, Momx, Momy, vol)

        # get time step (CFL) = dx / max signal speed
        dt = courant_fac * np.min(dx / (1 + np.sqrt(vx**2 + vy**2)))
        plot_this_turn = False
        if t + dt > output_count * t_end / Nout:
            dt = output_count * t_end / Nout - t
            plot_this_turn = True

        # calculate gradients
        rho_dx, rho_dy = get_gradient(rho, dx)
        vx_dx, vx_dy = get_gradient(vx, dx)
        vy_dx, vy_dy = get_gradient(vy, dx)
        P_dx = rho_dx
        P_dy = rho_dy

        # extrapolate half-step in time
        rho_prime = rho - 0.5 * dt * (
            vx * rho_dx + rho * vx_dx + vy * rho_dy + rho * vy_dy
        )
        vx_prime = vx - 0.5 * dt * (vx * vx_dx + vy * vx_dy + (1 / rho) * P_dx)
        vy_prime = vy - 0.5 * dt * (vx * vy_dx + vy * vy_dy + (1 / rho) * P_dy)

        # extrapolate in space to face centers
        rho_XL, rho_XR, rho_YL, rho_YR = extrap_to_face(rho_prime, rho_dx, rho_dy, dx)
        vx_XL, vx_XR, vx_YL, vx_YR = extrap_to_face(vx_prime, vx_dx, vx_dy, dx)
        vy_XL, vy_XR, vy_YL, vy_YR = extrap_to_face(vy_prime, vy_dx, vy_dy, dx)

        # compute fluxes (local Lax-Friedrichs/Rusanov)
        flux_Mass_X, flux_Momx_X, flux_Momy_X = get_flux(
            rho_XL, rho_XR, vx_XL, vx_XR, vy_XL, vy_XR
        )
        flux_Mass_Y, flux_Momy_Y, flux_Momx_Y = get_flux(
            rho_YL, rho_YR, vy_YL, vy_YR, vx_YL, vx_YR
        )

        # update solution
        Mass = apply_fluxes(Mass, flux_Mass_X, flux_Mass_Y, dx, dt)
        Momx = apply_fluxes(Momx, flux_Momx_X, flux_Momx_Y, dx, dt)
        Momy = apply_fluxes(Momy, flux_Momy_X, flux_Momy_Y, dx, dt)

        # update time
        t += dt

        # plot in real time
        if plot_this_turn:
            plt.cla()
            plot_field = 1.0 * rho
            plt.imshow(plot_field, cmap=cmap)
            plt.clim(0.06, 0.5)
            ax = plt.gca()
            ax.invert_yaxis()
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            ax.set_aspect("equal")
            output_count += 1
            plt.pause(0.001)

    # Save figure
    plt.savefig("finitevolume.png", dpi=240)
    plt.show()

    return


if __name__ == "__main__":
    main()
