import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredText
import radmc3dPy as radmc
import sys
import astropy.constants as c
au = c.au.cgs.value
c0 = c.c.cgs.value # Speed of light in vacuum
nu0 = 230.5380000*1e9 # CO J 2-1 in Hz

# Command line arguments for this plotting script
# Usage: python plot_image.py [image file] [type of plot] [moment]
file_name = 'image.out'
plot_moment_map = False
plot_channel_maps = False
plot_peak_Tb = False
moment = 0
if len(sys.argv) > 1:
    file_name = sys.argv[1]
if len(sys.argv) > 2:
    plot_moment_map = sys.argv[2].lower() == "moment"
    plot_channel_maps = sys.argv[2].lower() == "channels"
    plot_peak_Tb = sys.argv[2].lower() == "peaktb"
if len(sys.argv) > 3:
    moment = int(sys.argv[3])

image = radmc.image.readImage(file_name)

fig, ax = plt.subplots(1,1,figsize=(8,5))
if plot_moment_map:
    cmap = "plasma"
    if moment == 1: cmap="seismic"
    # Rotate the data to match the implot orientation
    rotated_data = image.image[:,::-1,:].transpose(1,0,2).squeeze()
    image.image = rotated_data
    image.plotMomentMap(moment=moment,au=True,cmap=cmap,nu0=nu0)
if plot_peak_Tb:
    cmap = "cividis"
    # Rotate the data to match the implot orientation
    rotated_data = image.image[:,::-1,:].transpose(1,0,2).squeeze()
    image.image = rotated_data
    Tb = image.compute_brightness_temperature()
    peak_Tb = Tb.max(axis=-1)
    x = image.x / au
    y = image.y / au
    ext = (x[0], x[-1], y[0], y[-1])
    ax.imshow(peak_Tb,extent=ext,cmap=cmap)
    ax.set_xlabel("X [au]")
    ax.set_ylabel("Y [au]")
if plot_channel_maps:
    cmap = "GnBu_r"
    fig, ax = plt.subplots(4,4,figsize=(16,16), sharex=True, sharey=True)
    ax = ax.flatten()
    # Rotate the data to match the implot orientation
    rotated_data = image.image[:,::-1,:].transpose(1,0,2).squeeze()
    image.image = rotated_data
    ifreqs = np.linspace(0,image.image.shape[2]-1,16,dtype=int)
    x = image.x / au
    y = image.y / au
    ext = (x[0], x[-1], y[0], y[-1])
    v_kms = c0 * (nu0 - image.freq) / nu0 / 1e5
    for ifreq, a in zip(ifreqs,ax):
        a.imshow(image.image[:,:,ifreq],extent=ext,cmap=cmap,vmin=5e-14,vmax=2e-12)
        a.add_artist(AnchoredText(f"$\\Delta v$ = {v_kms[ifreq]:.1f} km/s", loc="upper right"))
        a.tick_params(axis="both", labelleft=False, labelbottom=False)
    for a in ax[::4]:
        a.tick_params(axis="y", labelleft=True)
        a.set_ylabel("Y [au]")
    for a in ax[-4:]:
        a.tick_params(axis="x", labelbottom=True)
        a.set_xlabel("X [au]")
    fig.subplots_adjust(wspace=0,hspace=0)
if not (plot_channel_maps or plot_moment_map or plot_peak_Tb):
    # Note: Data is rotated by plotImage, no need to do it yourself
    radmc.image.plotImage(image, au=True, log=True, bunit='inu', cmap="magma", fig=fig, ax=ax)
fig.savefig(file_name.replace(".out", ".pdf"), format="pdf", bbox_inches="tight")
