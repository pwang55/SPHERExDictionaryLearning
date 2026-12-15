import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from . import lib_dictlearn as libs
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
from astropy.stats import sigma_clipped_stats

def zs_zp(
        zs,
        zp,
        zerr,
        frac_err_cutoff=0.2,
        zmin=0.0,
        zmax=3.0,
        ylim2=0.5,
        hex1_kws=None,
        hex2_kws=None,
        rc_kws=None,
        cbar_kws=None,
        plot_kws=None,
        gridspec_kw=None,
        savefig_kws=None,
        savefig=False,
        output_dir='',
        filename='zp_zs.png',
        # title='',
        xlabel='True Redshift',
        ylabel1='Estimated Redshift',
        ylabel2=r'$\Delta z/(1+z_{True})$',
):
    '''
    Plot photo-z vs spec-z with hexbin style
    '''
    output_dir = Path(output_dir)

    extent1 = [zmin, zmax, zmin, zmax]
    extent2 = [zmin, zmax, -ylim2, ylim2]

    rc_kws = {
        'figure.figsize': (5.5, 6),
        'axes.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.4,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        # 'legend.fontsize': 12,
        # 'legend.framealpha': 0.9,
        # 'legend.loc': 'upper left',
        # 'savefig.dpi': 300,
    } | (rc_kws or {})

    hex1_kws = {
        "gridsize": 100,
        "cmap": "viridis",
        "mincnt": 1,
        "extent": extent1,
        "bins": 'log',
    } | (hex1_kws or {})

    hex2_kws = {
        "gridsize": (100, 20),
        "cmap": "viridis",
        "mincnt": 1,
        "extent": extent2,
        "bins": 'log',
    } | (hex2_kws or {})

    cbar_kws = {
        'shrink': 1.0,
        'pad': 0.02,
        'label': 'Number of sources'
    } | (cbar_kws or {})

    plot_kws = {
        'linewidth': 1.5,
        'alpha': 0.8,
        'color': 'salmon',
    } | (plot_kws or {})

    gridspec_kw = {
        'height_ratios': [3, 1],
    } | (gridspec_kw or {})

    savefig_kws = {
        'dpi': 300,
        'bbox_inches': 'tight',
        'transparent': False,
    } | (savefig_kws or {})

    # nmad, eta = libs.nmad_eta(zs=zs, zp=zp)
    dz_1pz = (zp - zs) / (1+zs)
    frac_err = zerr / (1+zp)
    mask = frac_err < frac_err_cutoff
    zs = zs[mask]
    zp = zp[mask]
    dz_1pz = dz_1pz[mask]
    nmad, eta = libs.nmad_eta(zs, zp)

    with plt.rc_context(rc_kws):
        fig, ax = plt.subplots(2, 1, sharex=True, gridspec_kw=gridspec_kw)
        ax[0].set_xlim(zmin, zmax)
        ax[0].set_ylim(zmin, zmax)
        ax[1].set_ylim(-ylim2, ylim2)

        hb1 = ax[0].hexbin(zs, zp, **hex1_kws)
        hb2 = ax[1].hexbin(zs, dz_1pz, **hex2_kws)
        cb1 = fig.colorbar(hb1, ax=ax[0], **cbar_kws)
        cb2 = fig.colorbar(hb2, ax=ax[1], **cbar_kws)

        ax[0].plot([zmin, zmax], [zmin, zmax], **plot_kws)
        ax[1].plot([zmin, zmax], [0,0], **plot_kws)

        # ax[0].legend()
        # fig.suptitle(title)
        fig.suptitle(f'NMAD={nmad:.5f}, catastrophic rate={eta*100:.2f}%')
        ax[1].set_xlabel(xlabel)
        ax[0].set_ylabel(ylabel1)
        ax[1].set_ylabel(ylabel2)
        fig.tight_layout()

        if savefig:
            plt.savefig(output_dir / filename, **savefig_kws)


def hexbin_binplots(
        zs,
        zp,
        zerr,
        zmax=3.0,
        normalize_all=False,
        hex_kws=None,
        plot_kws=None,
        text_kws=None,
        rc_kws=None,
        cbar_kws=None,
        savefig_kws=None,
        layout_kws=None,
        show_capped_mincnt=False,
        savefig=False,
        output_dir='',
        filename='hexbin_binplots.png',
        title=None,
        xlabel=r'$z_{spec}$',
        ylabel=r'$z_{est}$',
):
    '''
    Plot 6 hexbin plots for 5 accuracy bins and total zstd/(1+zbest) < 0.2
    '''

    output_dir = Path(output_dir)
    if np.atleast_1d(zmax).shape[0] == 1:
        zmax = np.full(shape=6, fill_value=zmax)

    extents = [[0, zmax[i], 0, zmax[i]] for i in range(6)]

    hex_kws = {
        "gridsize": 75,
        "cmap": "viridis",
        "mincnt": 1,
        # "extent": extent1,
        "bins": 'log',
    } | (hex_kws or {})

    capped_hex_kws = hex_kws | {
        'alpha': 0.1,
        'mincnt': 1,
    }

    plot_kws = {
        'linewidth': 1.5,
        'alpha': 0.8,
        'color': 'salmon',
    } | (plot_kws or {})

    text_kws = {
        'x': 0.05,
        'y': 0.95,
        'fontsize': 8,
        'ha': 'left',
        'va': 'top',
        'color': 'black',
    } | (text_kws or {})

    text_kws['bbox'] = {
        'boxstyle': 'round',
        'facecolor': 'white',
        'edgecolor': 'gray',
        'alpha': 0.3,
    } | (text_kws.get('bbox') or {})

    rc_kws = {
        'figure.figsize': (10, 5),
        'axes.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.4,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
    } | (rc_kws or {})

    cbar_kws = {
        'shrink': 1.0,
        'pad': 0.02,
        # 'label': 'Number of sources',
        # 'labelsize': 8,
    } | (cbar_kws or {})

    layout_kws = {
        'rect': [0.02, 0, 1, 1],
        'pad': 1.0,
        'w_pad': 1.0,
        'h_pad': 1.0,
    } | (layout_kws or {})

    savefig_kws = {
        'dpi': 300,
        'bbox_inches': 'tight',
        'transparent': False,
    } | (savefig_kws or {})

    sigma_ranges = [
            (0, 0.003),
            (0.003, 0.01),
            (0.01, 0.03),
            (0.03, 0.1),
            (0.1, 0.2),
            (0.0, 0.2)
        ]

    frac_err = zerr / (1+zp)

    with plt.rc_context(rc_kws):
        
        fig, ax = plt.subplots(2, 3)
        hb_list = [None] * 6

        for i in range(len(sigma_ranges)):
            low, high = sigma_ranges[i]
            zmaxi = zmax[i]
            row = i // 3
            col = i % 3
            axi = ax[row, col]
            axi.set_xlim(0, zmaxi)
            axi.set_ylim(0, zmaxi)

            mask = (frac_err<sigma_ranges[i][1]) & (frac_err>=sigma_ranges[i][0])
            zsi = zs[mask]
            zpi = zp[mask]
            ngals_i = len(zpi)

            if ngals_i > 0:
                dzi = zpi - zsi
                err_dist_i = dzi / (1+zsi)
                nmad_i, eta_i = libs.nmad_eta(zs=zsi, zp=zpi)
                bias_i = np.mean(err_dist_i)
                text = (
                    f"NMAD: {nmad_i:.5f}\n"
                    fr"$\eta$: {100*eta_i:.3f}%"+'\n'
                    f"Bias: {bias_i:.5f}\n"
                    fr"$N_g$: {ngals_i}"
                )

                if hex_kws['mincnt'] > 1 and show_capped_mincnt:
                    axi.hexbin(zsi, zpi, extent=extents[i], **capped_hex_kws)
                hb = axi.hexbin(zsi, zpi, extent=extents[i], **hex_kws)
                hb_list[i] = hb
                cb = fig.colorbar(hb, ax=axi, **cbar_kws)

                axi.text(s=text, transform=axi.transAxes, **text_kws,)

            axi.plot([0, zmaxi], [0, zmaxi], **plot_kws)
            axi.set_title(fr"{low}$<\sigma_{{z/(1+z)}}<${high}")
        if normalize_all and hb_list[-1] is not None:
            vmax_all = hb_list[-1].get_clim()[1]

            for hb in hb_list:
                if hb is not None:
                    hb.set_clim(vmin=1, vmax=vmax_all)

        if title is not None:
            fig.suptitle(title)
        if xlabel is not None:
            fig.supxlabel(xlabel)
        if ylabel is not None:
            fig. supylabel(ylabel)
        fig.tight_layout(**layout_kws)
        if savefig:
            plt.savefig(output_dir / filename, **savefig_kws)


def err_hist(
        zs,
        zp,
        zerr,
        hist_kws=None,
        plot_kws=None,
        text_kws=None,
        rc_kws=None,
        layout_kws=None,
        savefig_kws=None,
        savefig=False,
        gaussian_pts=100,
        output_dir='',
        filename='hexbin_binplots.png',
        title=None,
        hist_limits=[0.01, 0.05, 0.1, 0.2, 0.5, 0.5],
):
    '''
    Plot (zp-zs)/(1+zs) histogram for all accuracy bins
    '''

    output_dir = Path(output_dir)

    hist_kws = {
        'bins': 50,
        'color': 'teal',
        'alpha': 0.7,
    } | (hist_kws or {})

    plot_kws = {
        'linewidth': 1.2,
        'alpha': 0.7,
        'color': 'tab:red',
    } | (plot_kws or {})

    text_kws = {
        'x': 0.05,
        'y': 0.95,
        'fontsize': 7,
        'ha': 'left',
        'va': 'top',
        'color': 'black',
    } | (text_kws or {})

    text_kws['bbox'] = {
        'boxstyle': 'round',
        'facecolor': 'white',
        'edgecolor': 'gray',
        'alpha': 0.4,
    } | (text_kws.get('bbox') or {})

    rc_kws = {
        'figure.figsize': (10, 5),
        'axes.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.4,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
    } | (rc_kws or {})

    layout_kws = {
        'rect': [0.0, 0, 1, 1],
        'pad': 1.0,
        'w_pad': 1.0,
        'h_pad': 1.0,
    } | (layout_kws or {})

    savefig_kws = {
        'dpi': 300,
        'bbox_inches': 'tight',
        'transparent': False,
    } | (savefig_kws or {})

    sigma_ranges = [
            (0, 0.003),
            (0.003, 0.01),
            (0.01, 0.03),
            (0.03, 0.1),
            (0.1, 0.2),
            (0.0, 0.2)
        ]

    frac_err = zerr / (1+zp)

    with plt.rc_context(rc_kws):
        
        fig, ax = plt.subplots(2, 3)

        for i in range(len(sigma_ranges)):
            row = i // 3
            col = i % 3
            low, high = sigma_ranges[i]
            axi = ax[row, col]
            axi.set_xlim(-hist_limits[i], hist_limits[i])

            mask = (frac_err<sigma_ranges[i][1]) & (frac_err>=sigma_ranges[i][0])
            zsi = zs[mask]
            zpi = zp[mask]

            ngals_i = len(zpi)
            # zerri = zerr[mask]
            dzi = zpi - zsi
            err_dist_i = dzi/(1 + zsi)
            nmad_i, eta_i = libs.nmad_eta(zs=zsi, zp=zpi)
            bias_i = np.mean(err_dist_i)
            med_frac_i = np.median(frac_err[mask])

            axi = ax[row, col]
            cts, _, _ = axi.hist(err_dist_i, range=[-hist_limits[i], hist_limits[i]],  **hist_kws)

            gaussian_x = np.linspace(-hist_limits[i], hist_limits[i], gaussian_pts)
            gaussian_y = np.max(cts) * np.exp(-gaussian_x**2/(2*med_frac_i**2))
            axi.plot(gaussian_x, gaussian_y, **plot_kws)

            text = (
                fr"NMAD: {nmad_i:.4f}"+'\n'
                fr"$\eta$: {eta_i*100:.2f}%"+'\n'
                fr"Bias: {bias_i:.4f}"+'\n'
                fr"$\sigma_{{z/(1+z)}}$: {med_frac_i:.4f}"+'\n'
                fr"$N_g$: {ngals_i}"
            )

            axi.text(s=text, transform=axi.transAxes, **text_kws,)

            axi.set_title(fr"{low}$<\sigma_{{z/(1+z)}}<${high}")
            # axi.set_xlabel(r'($z_{sp}$-$z_s$)/(1+$z_s$)')
            # axi.set_ylabel(r"$N_g$")

        if title is not None:
            fig.suptitle(title)
        fig.supxlabel(r'($z_{sp}$-$z_s$)/(1+$z_s$)')
        fig.supylabel(r"$N_g$")

        fig.tight_layout(**layout_kws)
        if savefig:
            plt.savefig(output_dir / filename, **savefig_kws)



def zscore(
        zs,
        zp,
        zerr,
        hist_kws=None,
        plot_kws=None,
        text_kws=None,
        rc_kws=None,
        layout_kws=None,
        savefig_kws=None,
        savefig=False,
        gaussian_pts=100,
        output_dir='',
        filename='zscore_binplots.png',
        title=None,
        hist_limits=5.0,
):
    '''
    Plot (zp-zs)/(sigma_z histogram (z-score) for all accuracy bins
    '''

    output_dir = Path(output_dir)

    hist_kws = {
        'bins': 50,
        'color': 'salmon',
        'alpha': 0.8,
    } | (hist_kws or {})

    plot_kws = {
        'linewidth': 1.2,
        'alpha': 0.5,
        'color': 'k',
    } | (plot_kws or {})

    text_kws = {
        'x': 0.05,
        'y': 0.95,
        'fontsize': 7,
        'ha': 'left',
        'va': 'top',
        'color': 'black',
    } | (text_kws or {})

    text_kws['bbox'] = {
        'boxstyle': 'round',
        'facecolor': 'white',
        'edgecolor': 'gray',
        'alpha': 0.4,
    } | (text_kws.get('bbox') or {})

    rc_kws = {
        'figure.figsize': (10, 5),
        'axes.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.4,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
    } | (rc_kws or {})

    layout_kws = {
        'rect': [0.0, 0, 1, 1],
        'pad': 1.0,
        'w_pad': 1.0,
        'h_pad': 1.0,
    } | (layout_kws or {})

    savefig_kws = {
        'dpi': 300,
        'bbox_inches': 'tight',
        'transparent': False,
    } | (savefig_kws or {})

    sigma_ranges = [
            (0, 0.003),
            (0.003, 0.01),
            (0.01, 0.03),
            (0.03, 0.1),
            (0.1, 0.2),
            (0.0, 0.2)
        ]

    frac_err = zerr / (1+zp)

    with plt.rc_context(rc_kws):
        
        fig, ax = plt.subplots(2, 3)

        for i in range(len(sigma_ranges)):
            row = i // 3
            col = i % 3
            low, high = sigma_ranges[i]
            axi = ax[row, col]
            axi.set_xlim(-hist_limits, hist_limits)

            mask = (frac_err<sigma_ranges[i][1]) & (frac_err>=sigma_ranges[i][0])
            zsi = zs[mask]
            zpi = zp[mask]
            zerri = zerr[mask]

            ngals_i = len(zpi)
            dzi = zpi - zsi
            zscore_i = dzi / zerri
            mean_zscore_i = np.mean(zscore_i)
            sig_zscore_i = np.std(zscore_i)

            mean_zscore_i, _, sig_zscore_i = sigma_clipped_stats(
                zscore_i,
                sigma=3.0,
                maxiters=5,
            )

            axi = ax[row, col]
            cts, _, _ = axi.hist(zscore_i, range=[-hist_limits, hist_limits],  **hist_kws)

            gaussian_x = np.linspace(-hist_limits, hist_limits, gaussian_pts)
            gaussian_y = np.max(cts) * np.exp(-gaussian_x**2/(2))
            axi.plot(gaussian_x, gaussian_y, **plot_kws)

            text = (
                fr"($\mu$, $\sigma$)=({mean_zscore_i:.2f}, {sig_zscore_i:.2f})"
            )

            axi.text(s=text, transform=axi.transAxes, **text_kws,)
            axi.set_title(fr"{low}$<\sigma_{{z/(1+z)}}<${high}")

        if title is not None:
            fig.suptitle(title)
        fig.supxlabel(r'($z_{sp}$-$z_s$)/$\sigma_z$')
        fig.supylabel(r"$N_g$")

        fig.tight_layout(**layout_kws)
        if savefig:
            plt.savefig(output_dir / filename, **savefig_kws)


def qq_binplots(
        ztrue_pit,
        zp,
        zerr,
        line_kws=None,
        ref_kws=None,
        rc_kws=None,
        layout_kws=None,
        savefig_kws=None,
        savefig=False,
        output_dir='',
        filename='qq_binplots.png',
        title=None,
):
    '''
    Plot quantile-quantile plots in all accuracy bins
    '''

    output_dir = Path(output_dir)

    sigma_ranges = [
            (0, 0.003),
            (0.003, 0.01),
            (0.01, 0.03),
            (0.03, 0.1),
            (0.1, 0.2),
            (0.0, 0.2)
        ]

    line_kws = {
        'linestyle': '-',
        'linewidth': 1.5,
        'alpha': 0.8,
        'color': 'tab:red',
    } | (line_kws or {})

    ref_kws = {
        'linestyle': '--',
        'linewidth': 1.0,
        'alpha': 0.6,
        'color': 'tab:green',
    } | (ref_kws or {})

    rc_kws = {
        'figure.figsize': (10, 5),
        'axes.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.4,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
    } | (rc_kws or {})

    layout_kws = {
        'rect': [0.0, 0, 1, 1],
        'pad': 1.0,
        'w_pad': 1.0,
        'h_pad': 1.0,
    } | (layout_kws or {})

    savefig_kws = {
        'dpi': 300,
        'bbox_inches': 'tight',
        'transparent': False,
    } | (savefig_kws or {})

    frac_err = zerr / (1+zp)

    with plt.rc_context(rc_kws):
        
        fig, ax = plt.subplots(2, 3)

        for i in range(len(sigma_ranges)):
            row = i // 3
            col = i % 3
            low, high = sigma_ranges[i]
            axi = ax[row, col]

            mask = (frac_err<sigma_ranges[i][1]) & (frac_err>=sigma_ranges[i][0])
            zpit_i = ztrue_pit[mask]
            ndat_i = len(zpit_i)
            zpit_i_sorted = np.sort(zpit_i)
            zpit_i_th = (np.arange(ndat_i)-0.5)/ndat_i

            if sum(mask) > 0:
                axi.plot(zpit_i_th, zpit_i_sorted, **line_kws)
                axi.plot([0,1], [0,1], **ref_kws)
                axi.set_xlim(0,1)
                axi.set_ylim(0,1)
            axi.set_title(fr"{low}$<\sigma_{{z/(1+z)}}<${high}")

        if title is not None:
            fig.suptitle(title)
        fig.supxlabel('Theoretical Quantiles')
        fig.supylabel('Empirical Quantiles')
        fig.tight_layout(**layout_kws)
        if savefig:
            plt.savefig(output_dir / filename, **savefig_kws)

def larslasso_fit_path(
        
):
    '''
    Plot LARS-lasso fit coefficient path, correlation path and estimator path
    '''
