import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
# from . import lib_dictlearn as libs
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
from astropy.stats import sigma_clipped_stats
from . import utilities as utils
from . import fitting
from . import specdictionary as specdict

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
    nmad, eta = utils.nmad_eta(zs, zp)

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
                nmad_i, eta_i = utils.nmad_eta(zs=zsi, zp=zpi)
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
            nmad_i, eta_i = utils.nmad_eta(zs=zsi, zp=zpi)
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

def larslasso_path(
        z,
        lamb_obs,
        spec_obs,
        err_obs,
        specdictionary=None,
        lamb_rest=None,
        D_rest=None,
        D_obs=None,
        use_D_obs=True,
        alpha_bank=None,
        alpha=0.0,
        alpha_sig=0.0,
        larslasso_kws=None,
        alpha_plot_kws=None,
        coef_plot_kws=None,
        estimator_plot_kws=None,
        print_path=False,
        rc_kws=None,
        ax_kws=None,
        layout_kws=None,
        savefig_kws=None,
        savefig=False,
        output_dir='',
        filename='larslasso_path.png',
        title=None,
        filters=None,
        conv=False,
):
    '''
    Plot LARS-lasso fit coefficient path, correlation path and estimator path
    '''

    output_dir = Path(output_dir)

    larslasso_kws = {
        'positive': True,
        'center_Xy': False,
        'unit_X': True,
        'unit_y': True,
    } | (larslasso_kws or {})

    alpha_plot_kws = {
        # 'linestyle': '-',
        'markersize': 6,
        'linewidth': 1.5,
        'alpha': 0.8,
        'color': 'tab:blue',
    } | (alpha_plot_kws or {})

    coef_plot_kws = {
        'linestyle': '-',
        # 'markersize': 6,
        'linewidth': 1.0,
        'alpha': 0.8,
        # 'color': 'tab:blue',
    } | (coef_plot_kws or {})

    estimator_plot_kws = {
        # 'linestyle': '-',
        'markersize': 6,
        'linewidth': 1.5,
        'alpha': 0.6,
        # 'color': 'tab:blue',
    } | (estimator_plot_kws or {})

    ax_kws = {
        "xscale": "linear",
        "yscale": "linear",
    } | (ax_kws or {})

    rc_kws = {
        'figure.figsize': (6, 6),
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

    lamb_rest, D_rest, _, D_obs, alpha_bank = fitting._prepare_dicts(
        specdictionary=specdictionary,
        lamb_rest=lamb_rest,
        D_rest=D_rest,
        D_obs=D_obs,
        alpha_bank=alpha_bank,
        use_D_obs=use_D_obs,
    )

    processed_dicts = specdict.process_Dicts(
        spec_obs,
        err_obs,
        D_rest=D_rest,
        D_obs=D_obs,
        alpha_bank=alpha_bank,
        use_D_obs=use_D_obs
    )

    D_rest = processed_dicts['D_rest']
    D_obs = processed_dicts['D_obs']

    D_zinput = utils.apply_redshift(D_rest, z, lamb_rest, lamb_obs, filters=filters, conv=conv)
    if D_obs is not None:
        D_zinput = np.vstack((D_obs, D_zinput)) 

    X = (D_zinput/err_obs).T
    y = spec_obs/err_obs

    alpha_1sig = 1/np.linalg.norm(y)
    alpha_3sig = 3 * alpha_1sig

    coef, b, _, _, coef_path, alpha_path = fitting.fit_model_larslasso(
        D_thisz=D_zinput,
        spec_obs=spec_obs,
        err_obs=err_obs,
        alpha=alpha,
        alpha_sig=alpha_sig,
        **larslasso_kws
    )

    nsteps = len(coef_path)
    cp_path = np.zeros(nsteps)
    bic_path = np.zeros(nsteps)
    chi2_path = np.zeros(nsteps)
    ns = spec_obs.shape[0]

    for i in range(nsteps):
        coef = coef_path[i]
        model = (X @ coef + b) * err_obs
        chi2 = np.sum((spec_obs-model)**2/err_obs**2)
        chi2_path[i] = chi2
        cp_path[i] = chi2 - ns * 2*i
        bic_path[i] = chi2 + np.log(ns)*i

    idx_alpha_min_cp = np.argmin(cp_path)
    idx_alpha_min_bic = np.argmin(bic_path)
    alpha_cp = alpha_path[idx_alpha_min_cp]
    alpha_bic = alpha_path[idx_alpha_min_bic]

    ncoefs_nonzero = np.sum(coef!=0)
    x_coords = np.arange(coef_path.shape[0])
    alpha_now = max(alpha, alpha_1sig * alpha_sig)

    with plt.rc_context(rc_kws):

        fig, ax = plt.subplots(3, 1, sharex=True)

        ax[0].plot(x_coords, coef_path, **coef_plot_kws)
        ax[0].set_title(fr'Coefficient path, $n_A$={ncoefs_nonzero}, $\alpha={alpha_now}$, positive={larslasso_kws['positive']}')
        ax[0].set_ylabel("Coefficients")

        ax[1].plot(x_coords, alpha_path[:len(x_coords)], '.-', **alpha_plot_kws)
        ax[1].plot(x_coords, np.full(x_coords.shape, alpha_3sig), '--', linewidth=0.8, alpha=0.6, label=fr'3-$\sigma$')
        ax[1].plot(x_coords, np.full(x_coords.shape, alpha_1sig), linewidth=0.8, alpha=0.6, label=fr'1-$\sigma$')
        if alpha_now > 0:
            ax[1].plot(x_coords, np.full(x_coords.shape, alpha_now), '-', linewidth=1, alpha=0.8, label=f'{alpha_now:.4f}')
        ax[1].set_title(fr'Correlation path')
        ax[1].legend()
        ax[1].set_ylabel(r"$\alpha_k$")

        ax[2].plot(x_coords, cp_path, '.-', **estimator_plot_kws, label=r'$C_p$')
        ax[2].plot(x_coords, bic_path, '.-', **estimator_plot_kws, label='BIC')
        ax[2].set_xlabel('Steps (k)')
        ax[2].set_title(fr"$\alpha_{{cp}}$={alpha_cp:.4f} ({idx_alpha_min_cp}), $\alpha_{{BIC}}$={alpha_bic:.4f} ({idx_alpha_min_bic})")
        ax[2].set_ylabel('Estimators')
        ax[2].legend()
        ax[2].xaxis.set_major_locator(MaxNLocator(integer=True))

        for axi in ax[1:]:
            axi.set(**ax_kws)
        
        if title is not None:
            fig.suptitle(title)
        fig.tight_layout(**layout_kws)
        if savefig:
            plt.savefig(output_dir / filename, **savefig_kws)

    if print_path:
        print('alpha path:\t', alpha_path)
        print('Cp path:\t', cp_path)
        print('BIC path:\t', bic_path)

def plot_bestfit_zgrid(
        lamb_obs,
        spec_obs,
        err_obs,
        zspec=None,
        specdictionary=None,
        lamb_rest=None,
        D_rest=None,
        D_allz=None,
        D_obs=None,
        use_D_obs=True,
        alpha_bank=None,
        zgrid=None,
        alpha=0.0,
        alpha_sig=0.0,
        larslasso_zgrid_kws=None,
        marginalize_zgrid_kws=None,
        filters=None,
        conv=False,
        dz=0.002,
        zmin=0.0,
        zmax=3.0,
        scale_1plusz=True,
        pz=None,
        ztype='zpeak',
        plot_type='both',
        pdf_type='pdf',
        span_type='both',
        pdf_ncoef_color=True,
        sed_errorbar_kws=None,
        sed_model_plot_kws=None,
        sed_ax_kws=None,
        pdf_scatter_kws=None,
        pdf_plot_kws=None,
        pdf_ax_kws=None,
        divider_kws=None,
        zspec_vline_kws=None,
        zfit_vline_kws=None,
        vspan_kws=None,
        sigma_text_kws=None,
        sigma_bbox_kws=None,
        sed_legend_kws=None,
        pdf_legend_kws=None,
        rc_kws=None,
        layout_kws=None,
        savefig_kws=None,
        savefig=False,
        output_dir='',
        filename='bestfit_zgrid.png',
        title=None,
):
    """
    Plot observed spectra, fitted SED models and redshift PDFs
    from LARS-lasso, marginalization, or both.

    ztype : {'zpeak', 'zbest', 'zmed'}
        Redshift statistic at which the SED model is evaluated.

    plot_type : {'larslasso', 'marginalized', 'both'}
        Which redshift estimation methods to plot.

    pdf_type : {'pdf', 'logpdf'}
        PDF representation to plot.

    span_type : {None, 'larslasso', 'marginalized', 'both'}
        Which credible intervals to display.
        Only intervals of plotted methods will be displayed.

    pdf_ncoef_color : bool, default=True
        Color the PDF by the number of active LARS-lasso templates.
        If both methods are plotted, only the LARS-lasso PDF is
        color-coded. If only marginalization is plotted, an additional
        LARS-lasso grid fit is performed to obtain coefficient counts.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : tuple
        SED and PDF Axes.
    """

    # --------------------------------------------------
    # Validate settings
    # --------------------------------------------------

    if ztype not in ('zpeak', 'zbest', 'zmed'):
        raise ValueError("ztype must be 'zpeak', 'zbest' or 'zmed'")

    if plot_type not in ('larslasso', 'marginalized', 'both'):
        raise ValueError("Invalid plot_type")

    if pdf_type not in ('pdf', 'logpdf'):
        raise ValueError("pdf_type must be 'pdf' or 'logpdf'")

    if span_type not in (None, 'larslasso', 'marginalized', 'both'):
        raise ValueError("Invalid span_type")

    methods = (
        ('larslasso', 'marginalized')
        if plot_type == 'both'
        else (plot_type,)
    )

    method_labels = {
        'larslasso': 'LARS-lasso',
        'marginalized': 'Marginalized',
    }

    method_colors = {
        'larslasso': 'tab:blue',
        'marginalized': 'tab:orange',
    }

    # Determine which PDF receives coefficient coloring
    color_method = None

    if pdf_ncoef_color:
        color_method = (
            'larslasso' if 'larslasso' in methods
            else 'marginalized'
        )

    # --------------------------------------------------
    # Fitting settings
    # --------------------------------------------------

    larslasso_zgrid_kws = {
        'positive': True,
        'error': True,
        'path': False,
    } | (larslasso_zgrid_kws or {})

    marginalize_zgrid_kws = (marginalize_zgrid_kws or {}) | {
        'zoutput': None,
    }

    # Only pass settings supported by fit_z()
    fit_z_keys = {
        'positive',
        'center_Xy',
        'unit_X',
        'unit_y',
        'best_estimator',
        'max_feature',
        'active_ols',
    }

    fit_z_kws = {
        k: v for k, v in larslasso_zgrid_kws.items()
        if k in fit_z_keys
    }

    fit_z_kws['path'] = False

    # --------------------------------------------------
    # Plotting settings
    # --------------------------------------------------

    sed_errorbar_kws = {
        'fmt': 'o',
        'markersize': 4,
        'markerfacecolor': 'none',
        'markeredgecolor': 'cadetblue',
        'markeredgewidth': 0.8,
        'capsize': 3,
        'elinewidth': 0.8,
        'alpha': 0.6,
    } | (sed_errorbar_kws or {})

    sed_model_plot_kws = {
        'linewidth': 1.5,
        'alpha': 0.8,
    } | (sed_model_plot_kws or {})

    sed_ax_kws = {
        'xlabel': r'Wavelength [$\mu$m]',
        'ylabel': 'Flux',
        'xscale': 'linear',
        'yscale': 'linear',
    } | (sed_ax_kws or {})

    pdf_scatter_kws = {
        's': 6,
        'alpha': 0.8,
        'cmap': 'viridis',
    } | (pdf_scatter_kws or {})

    pdf_plot_kws = {
        'linewidth': 1.5,
        'alpha': 0.5,
    } | (pdf_plot_kws or {})

    pdf_ax_kws = {
        'xlabel': 'Redshift',
        'ylabel': pdf_type,
        'xscale': 'linear',
        'yscale': 'linear',
    } | (pdf_ax_kws or {})

    divider_kws = {
        'size': '3%',
        'pad': 0.05,
    } | (divider_kws or {})

    zspec_vline_kws = {
        'linestyle': '-',
        'linewidth': 1.5,
        'alpha': 0.7,
        'color': 'tab:red',
        'label': r'$z_{\rm spec}$',
    } | (zspec_vline_kws or {})

    zfit_vline_kws = {
        'linestyle': '--',
        'linewidth': 1.5,
        'alpha': 0.7,
    } | (zfit_vline_kws or {})

    vspan_kws = {
        'alpha': 0.12,
    } | (vspan_kws or {})

    sigma_text_kws = {
        'x': 0.03,
        'y': 0.97,
        'ha': 'left',
        'va': 'top',
        'fontsize': 8,
    } | (sigma_text_kws or {})

    sigma_bbox_kws = {
        'boxstyle': 'round,pad=0.3',
        'facecolor': 'white',
        'edgecolor': 'lightgray',
        'alpha': 0.2,
    } | (sigma_bbox_kws or {})

    sed_legend_kws = {
        'loc': 'best',
        'fontsize': 10,
        'framealpha': 0.8,
    } | (sed_legend_kws or {})

    pdf_legend_kws = {
        'loc': 'best',
        'fontsize': 9,
        'framealpha': 0.8,
    } | (pdf_legend_kws or {})

    rc_kws = {
        'figure.figsize': (8, 6),
        'axes.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.4,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
    } | (rc_kws or {})

    layout_kws = {
        'rect': [0.0, 0.0, 1.0, 1.0],
        'pad': 1.0,
        'w_pad': 1.0,
        'h_pad': 1.0,
    } | (layout_kws or {})

    savefig_kws = {
        'dpi': 300,
        'bbox_inches': 'tight',
        'transparent': False,
    } | (savefig_kws or {})

    # --------------------------------------------------
    # Prepare redshift grid
    # --------------------------------------------------

    zgrid = fitting._prepare_zgrid(
        zgrid, zmin, zmax, dz, scale_1plusz
    )

    # --------------------------------------------------
    # Extract dictionary information without precomputing
    # --------------------------------------------------

    lamb_rest, D_rest, D_allz, D_obs, alpha_bank = (
        fitting._prepare_dicts(
            specdictionary=specdictionary,
            lamb_rest=lamb_rest,
            D_rest=D_rest,
            D_allz=D_allz,
            D_obs=D_obs,
            alpha_bank=alpha_bank,
            use_D_obs=use_D_obs,
            precompute=False,
        )
    )


    # Rest-frame templates are required for SED fitting
    if D_rest is None or lamb_rest is None:
        raise ValueError(
            "plot_bestfit_zgrid() requires D_rest and lamb_rest, "
            "either supplied directly or through a SpecDictionary "
            "instance. D_allz alone is insufficient because the "
            "SED model is evaluated at the selected redshift."
        )

    # --------------------------------------------------
    # Common fitting arguments
    # --------------------------------------------------

    fit_common_kws = {
        'lamb_obs': lamb_obs,
        'spec_obs': spec_obs,
        'err_obs': err_obs,
        'lamb_rest': lamb_rest,
        'D_rest': D_rest,
        'D_obs': D_obs,
        'alpha_bank': alpha_bank,
        'use_D_obs': use_D_obs,
        'alpha': alpha,
        'alpha_sig': alpha_sig,
        'filters': filters,
        'conv': conv,
    }

    fit_grid_kws = fit_common_kws | {
        'D_allz': D_allz,
        'zgrid': zgrid,
        'zspec': zspec,
        'pz': pz,
        'zmin': zmin,
        'zmax': zmax,
    }

    # --------------------------------------------------
    # Evaluate requested fitting methods
    # --------------------------------------------------

    results = {}

    for method in methods:

        if method == 'larslasso':

            result = fitting.larslasso_zgrid(
                **(larslasso_zgrid_kws | fit_grid_kws)
            )

        else:

            result = fitting.marginalize_zgrid(
                **(marginalize_zgrid_kws | fit_grid_kws)
            )

        # Evaluate SED model at the selected redshift
        result['sed_model'] = fitting.fit_z(
            z=result[ztype],
            **(fit_z_kws | fit_common_kws),
        )['model']

        result['frac_err'] = result['zstd'] / (1.0 + result['zbest'])
        results[method] = result

    # --------------------------------------------------
    # Obtain LARS-lasso coefficient counts if needed
    # --------------------------------------------------

    if pdf_ncoef_color:

        if 'larslasso' in results:

            # Reuse existing LARS-lasso fit
            larslasso_result = results['larslasso']

        else:

            # Additional LARS-lasso grid fit only for coloring
            larslasso_result = fitting.larslasso_zgrid(
                **(larslasso_zgrid_kws | fit_grid_kws | {
                    'path': False,
                    'error': False,
                })
            )

        ncoefs = (
            larslasso_result['ncoef_rest_zgrid']
            + larslasso_result['ncoef_obs_zgrid']
        )

        # Ensure counts correspond to the plotted redshift grid
        if not np.array_equal(
            larslasso_result['zgrid'],
            results[color_method]['zgrid'],
        ):
            raise ValueError(
                "LARS-lasso coefficient counts and plotted PDF "
                "must use the same redshift grid"
            )

        # Discrete colormap including zero active coefficients
        nmax = int(np.max(ncoefs))

        cmap = plt.get_cmap(
            pdf_scatter_kws['cmap'],
            nmax,
        )

        ticks = np.arange(1, nmax + 1)

        norm = mpl.colors.BoundaryNorm(
            boundaries=np.arange(0.5, nmax + 1.5, 1),
            ncolors=nmax,
        )

    # --------------------------------------------------
    # Plotting
    # --------------------------------------------------

    with plt.rc_context(rc_kws):

        fig, (ax_sed, ax_pdf) = plt.subplots(
            2, 1,
            constrained_layout=False,
        )

        # --------------------------------------------------
        # Observed SED
        # --------------------------------------------------

        valid = err_obs != 50000.0

        ax_sed.errorbar(
            lamb_obs[valid],
            spec_obs[valid],
            err_obs[valid],
            **sed_errorbar_kws,
        )

        # --------------------------------------------------
        # Plot SED models and PDFs
        # --------------------------------------------------

        sc = None

        for method, result in results.items():

            color = method_colors[method]
            label = method_labels[method]

            # ----------------------------------------------
            # SED model
            # ----------------------------------------------

            ax_sed.plot(
                lamb_obs,
                result['sed_model'],
                **({
                    'color': color,
                    'label': f'{label} {ztype} model',
                } | sed_model_plot_kws),
            )

            # ----------------------------------------------
            # Redshift PDF
            # ----------------------------------------------

            if method == color_method:

                if method == 'larslasso':
                    ax_pdf.plot(
                        result['zgrid'],
                        result[pdf_type],
                        **({
                            'color': 'tab:blue',
                            'zorder': 1,
                        } | pdf_plot_kws),
                    )

                sc = ax_pdf.scatter(
                    result['zgrid'],
                    result[pdf_type],
                    **(pdf_scatter_kws | {
                        'c': ncoefs,
                        'cmap': cmap,
                        'norm': norm,
                        'label': f'{label} {pdf_type}',
                    }),
                )

            else:

                ax_pdf.plot(
                    result['zgrid'],
                    result[pdf_type],
                    **({
                        'color': color,
                        'label': f'{label} {pdf_type}',
                    } | pdf_plot_kws),
                )

            # ----------------------------------------------
            # Selected redshift
            # ----------------------------------------------

            ax_pdf.axvline(
                result[ztype],
                **({
                    'color': color,
                    'label': f'{label} {ztype}',
                } | zfit_vline_kws),
            )

            # ----------------------------------------------
            # Credible interval
            # ----------------------------------------------

            if span_type in (method, 'both'):

                zl = result['zlower']
                zu = result['zupper']

                if (
                    zl is not None
                    and zu is not None
                    and np.isfinite(zl)
                    and np.isfinite(zu)
                    and 0 <= zl <= zu
                ):

                    ax_pdf.axvspan(
                        zl,
                        zu,
                        **({
                            'color': color,
                            'label': f'{label} interval',
                        } | vspan_kws),
                    )

        # --------------------------------------------------
        # Spectroscopic redshift
        # --------------------------------------------------

        if zspec is not None and np.isfinite(zspec) and zspec >= 0:

            ax_pdf.axvline(
                zspec,
                **zspec_vline_kws,
            )

        # --------------------------------------------------
        # Colorbar for active LARS-lasso templates
        # --------------------------------------------------

        if sc is not None:

            divider = make_axes_locatable(ax_pdf)

            cax = divider.append_axes(
                'right',
                **divider_kws,
            )

            fig.colorbar(
                sc,
                cax=cax,
                ticks=ticks,
                label=r'$N_{\rm active}$ (LARS-lasso)',
            )


        # --------------------------------------------------
        # Display sigma_z/(1+z) textbos
        # --------------------------------------------------

        sigma_lines = []

        for method, result in results.items():
            symbol = 'L' if method == 'larslasso' else 'M'

            sigma_lines.append(
                rf'$\sigma_z^{{({symbol})}}/(1+z^{{({symbol})}})'
                rf'={result["frac_err"]:.3f}$'
            )

        ax_pdf.text(
            s='\n'.join(sigma_lines),
            transform=ax_pdf.transAxes,
            bbox=sigma_bbox_kws,
            **sigma_text_kws,
        )

        # --------------------------------------------------
        # Axis settings
        # --------------------------------------------------

        ax_sed.set(**sed_ax_kws)
        ax_pdf.set(**pdf_ax_kws)

        ax_sed.legend(**sed_legend_kws)
        ax_pdf.legend(**pdf_legend_kws)

        if title is not None:
            fig.suptitle(title)

        fig.tight_layout(**layout_kws)

        # --------------------------------------------------
        # Save figure
        # --------------------------------------------------

        if savefig:

            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            fig.savefig(
                output_dir / filename,
                **savefig_kws,
            )

    return fig, (ax_sed, ax_pdf)
