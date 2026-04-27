#%%
import os
import numpy as np
import astropy.constants as c
def cc(prop):
    return getattr(c,prop).cgs.value
import astropy.units as u
year = (1*u.year).cgs.value

#%%
# Wavelength grid

# Note: The wavelength unit is mircons, not centimeter!

lam1     = 0.1
lam2     = 7.0
lam3     = 25.
lam4     = 1.0e4
n12      = 20
n23      = 100
n34      = 30
lam12    = np.logspace(np.log10(lam1),np.log10(lam2),n12,endpoint=False)
lam23    = np.logspace(np.log10(lam2),np.log10(lam3),n23,endpoint=False)
lam34    = np.logspace(np.log10(lam3),np.log10(lam4),n34,endpoint=True)
lam      = np.concatenate([lam12,lam23,lam34])
nlam     = lam.size

# Stellar parameters

mstar    = cc("M_sun") # Stellar mass in g
rstar    = cc("R_sun") # Stellar radius in cm
tstar    = ((c.L_sun/(4*np.pi*c.R_sun**2*c.sigma_sb))**(1/4)).cgs.value # Stellar temperature in Kelvin
pstar    = np.array([0.,0.,0.]) # Position in cm

#%%
######################################################
# Write the wavelength grid: wavelength_micron.inp
# Write the star config file: stars.inp
######################################################
with open('wavelength_micron.inp','w+') as f:
    f.write('%d\n'%(nlam)) # Number of wavelength points
    for value in lam:
        f.write('%13.6e\n'%(value)) # Wavelength values

# Note: The wavelength points in stars.inp should generally match the grid defined in wavelength_micron, so it makes sense to always create them together
with open('stars.inp','w+') as f:
    f.write('2\n') # Format number (just keep at 2)
    f.write('1 %d\n\n'%(nlam)) # Number of stars & number of wavelength points (for stellar spectrum)
    f.write('%13.6e %13.6e %13.6e %13.6e %13.6e\n\n'%(rstar,mstar,pstar[0],pstar[1],pstar[2])) # Stellar properties
    for value in lam:
        f.write('%13.6e\n'%(value)) # Wavelength points (for stellar spectrum)
    f.write('\n%13.6e\n'%(-tstar)) # Flux at wavelength points (at 1 pc) OR negative stellar temperature to assume blackbody spectrum

#%%
# Grid parameters
nr       = 100
rin      = 30*cc("au")
rout     = 100*cc("au")
ntheta   = 32
zrmax    = 0.5
thetaup  = np.pi*0.5 - zrmax
ri       = np.logspace(np.log10(rin),np.log10(rout),nr+1)
rc       = 0.5 * ( ri[:-1] + ri[1:] )
r        = rc        # The radial grid of the analytic disk model
nphi     = 1
thetai   = np.linspace(thetaup,0.5e0*np.pi,ntheta+1)
phii     = np.linspace(0.e0,np.pi*2.e0,nphi+1)
thetac   = 0.5 * ( thetai[0:ntheta] + thetai[1:ntheta+1] )
phic     = 0.5 * ( phii[0:nphi] + phii[1:nphi+1] )
qq       = np.meshgrid(rc,thetac,phic,indexing='ij')
rr       = qq[0]
tt       = qq[1]
zr       = np.pi/2.e0 - qq[1]

# Compute simple temperature
lstar    = 4*np.pi*rstar**2*cc("sigma_sb")*tstar**4   # Stellar luminosity
flang    = 0.05      # The assumed constant radiative incidence angle
firr     = flang*lstar/(4*np.pi*r**2)     # Irradiative flux
tmid     = (firr/cc("sigma_sb"))**0.5             # Estimate of midplane temperature
cs       = np.sqrt(cc("k_B")*tmid/(2.3*cc("m_p")))   # Isothermal sound speed at midplane
omk      = np.sqrt(cc("G")*mstar/r**3)      # The Kepler angular frequency
hp       = cs/omk                      # The pressure scale height
hpr      = hp/r                        # The dimensionless hp
hh       = np.meshgrid(hp,thetac,phic,indexing='ij')[0]
hhr      = np.meshgrid(hpr,thetac,phic,indexing='ij')[0]

# Compute disk
sigmag0  = 1e1               # Sigma gas at 1 AU
plsig    = -1.0e0            # Powerlaw of the surface density
sigmag   = sigmag0 * (r/cc("au"))**plsig     # The surface density profile
sigmag_3d= np.meshgrid(sigmag,thetac,phic,indexing='ij')[0]
rhog     = ( sigmag_3d / (np.sqrt(2.e0*np.pi)*hh) ) * np.exp(-(zr**2/hhr**2)/2.e0)
rhod     = 0.01 * rhog      # Assume 1% dust-to-gas ratio

#%%
######################################################
# Write the model grid: amr_grid.inp
# Write the model dust density: dust_density.inp
######################################################
with open('amr_grid.inp','w+') as f:
    f.write('1\n')                       # iformat (just put 1)
    f.write('0\n')                       # AMR grid style  (0=regular grid, no AMR)
    f.write('100\n')                     # Coordinate system: spherical (0 = cartesian)
    f.write('0\n')                       # gridinfo (just put 0)
    if nphi > 1:
        f.write('1 1 1\n')               # Include r,theta,phi coordinates (important for AMR only)
    else:
        f.write('1 1 0\n')               # Include r,theta coordinates (important for AMR only)
    f.write('%d %d %d\n'%(nr,ntheta,nphi))  # Size of grid
    for value in ri:
        f.write('%13.6e\n'%(value))      # X coordinates (cell walls)
    for value in thetai:
        f.write('%13.6e\n'%(value))      # Y coordinates (cell walls)
    for value in phii:
        f.write('%13.6e\n'%(value))      # Z coordinates (cell walls)

with open('dust_density.inp','w+') as f:
    f.write('1\n')                       # Format number
    f.write('%d\n'%(nr*ntheta*nphi))     # Nr of cells
    f.write('1\n')                       # Nr of dust species
    data = rhod.ravel(order='F')         # Create a flat 1D array, use fortran-style indexing
    data.tofile(f, sep='\n', format="%13.6e")
    f.write('\n')

#%%
# Assume constant co abundance (no freezeout or similar)
abu_co = 1e-4
nco = rhog / (2.3*cc("m_p")) * abu_co 

# Assume Keplerian rotation for the gas velocity
omega   = np.sqrt(cc("G")*mstar/rr**3)
vr      = np.zeros((nr,ntheta,nphi))
vtheta  = np.zeros((nr,ntheta,nphi))
vphi    = rr*omega

#%%
######################################################################
# Write the model molecule number density: numberdens_{molname}.inp
# Write the model gas velocity: gas_velocity.inp
######################################################################
with open('numberdens_co.inp','w+') as f:
    f.write('1\n')                       # Format number
    f.write('%d\n'%(nr*ntheta*nphi))           # Nr of cells
    data = nco.ravel(order='F')          # Create a 1-D view, fortran-style indexing
    data.tofile(f, sep='\n', format="%13.6e")
    f.write('\n')

with open('gas_velocity.inp','w+') as f:
    f.write('1\n')                       # Format number
    f.write('%d\n'%(nr*ntheta*nphi))           # Nr of cells
    for k in range(nphi):
        for j in range(ntheta):
            for i in range(nr):
                # Make sure to also use Fortran-style indexing here: first index (r or x) is the fastest/inner-most loop
                f.write('%13.6e %13.6e %13.6e\n'%(vr[i,j,k],vtheta[i,j,k],vphi[i,j,k]))
    f.write('\n')
                
#%%
######################################################################################
# Write the molecular line config: lines.inp
# Write the molecular line list (weights, energies, ...): molecule_{molname}.inp
######################################################################################
with open('lines.inp','w') as f:
    f.write('2\n') # Format number
    f.write('1\n') # Number of gas species
    f.write('co    leiden    0    0    0\n') # Type of line data

# Obtain line list from the Leiden database
os.system("curl -fo molecule_co.inp https://home.strw.leidenuniv.nl/~moldata/datafiles/co.dat")

#%%
######################################################################################
# Write the opacity config file: dustopac.inp
######################################################################################
with open('dustopac.inp', 'w+') as f:
    f.write('2\n') # Format number
    f.write('1\n') # Nr of dust species
    f.write('-\n') # There needs to be a line with any number of any character (but not an empty line)
    f.write('1\n') # Type of scattering file (1 for "normal", 10 if it contains a scattering matrix)
    f.write('0\n') # 0 for thermal dust (quantum heating not implemented)
    f.write('dust\n') # Name of the dustkappa_{}.inp file

# Use optool to create the dust opacity
# Assumed dust composition: DIANA standard model, pyroxene (70% Mg) and carbon in a mass ratio of 0.87/0.13, 25% porosity
# -a size distribution from 1 to 3 microns, with 15 sample sizes, following power law with exponent -2.5
# -radmc Automatically produce output in RADMC compatible format, with the label 'dust' (which was chosen in dustopac.inp)
# -l read wavelength grid from wavelength_micron.inp to be consistent
os.system("optool pyr-mg70 0.87 c 0.13 -p 0.25 -a 1 3 2.5 15 -radmc dust -l wavelength_micron.inp")
#%%
nphot    = int(1e7)
nthreads = 12

######################################################
# Write the radmc config file: radmc3d.inp
######################################################
with open('radmc3d.inp','w+') as f:
    f.write('nphot = %d\n'%(nphot)) # Number of photons for Monte Carlo calculations
    f.write('scattering_mode_max = 1\n') # Degree of complexity for scattering. 0 = no scattering. 1 = isotropic scattering. 2 = Henyey-Greenstein scattering . 3 = tabulated phase function. 4 = polarization for last scattering event. 5 = full polarized scattering
    f.write('setthreads = %d\n'%(nthreads)) # Number of threads (set to number of cores)
    f.write('camera_incl_stars = 0\n') # Want to include the star in your image?
    f.write('tgas_eq_tdust = 1\n') # Assume gas temperature = dust temperature
    f.write('mc_scat_maxtauabs = 5\n') # Remove photon after it has travelled an optical depth of tau=5
# %%

# Commands for the tutorial:
"""
radmc3d mctherm
radmc3d image lambda 1200 incl 30 npix 400
radmc3d image lambda 2.2 incl 30 npix 400
radmc3d image iline 2 widthkms 3 linenlam 20 npix 100 incl 30
"""