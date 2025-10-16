from firedrake import *
from irksome import GaussLegendre, Dt, MeshConstant, TimeStepper

def scross(x, y):
    return x[0]*y[1] - x[1]*y[0]


def vcross(x, y):
    return as_vector([x[1]*y, -x[0]*y])


def scurl(x):
    return x[1].dx(0) - x[0].dx(1)


def vcurl(x):
    return as_vector([x.dx(1), -x.dx(0)])

def enstrophy(w):
    return assemble(0.5 * inner(w, w) * dx)

def energy(u):
    return assemble(0.5 * inner(u, u) * dx)


# Parameters
N = 2**5 # Mesh number
Re = Constant(2**2)
nu = Constant(0)

t = Constant(0)
dt = Constant(2**-12)
T = 1.0

butcher_tableau = GaussLegendre(1)

# Mesh and function space
mesh = UnitSquareMesh(N, N)
# one order higher
W = FunctionSpace(mesh, "CG", 2)          # ω ∈ CG_{p+1}
V = FunctionSpace(mesh, "BDM", 2)         # u ∈ BDM_{p+1}
Q = FunctionSpace(mesh, "DG", 1)              # p ∈ DG_p
Z = MixedFunctionSpace([W, V, Q])            # (ω, u, p)


# Manufactured solution for forcing term
x, y = SpatialCoordinate(mesh)

# Initial condition
z = Function(Z)
w, u, p = split(z)
u0 = Function(V)
wt, ut, pt = TestFunctions(Z)

# initial conditions
rho = Constant(30.0)    
delta = Constant(0.05) 

u1_expr = conditional(y <= 0.5,
                      tanh(rho * (y - 0.25)),
                      tanh(rho * (0.75 - y)))

u2_expr = delta * sin(2 * pi * x)
u_init = as_vector([u1_expr, u2_expr])

z.sub(0).interpolate(scurl(u_init))
z.sub(1).interpolate(u_init)

F = (
    inner(Dt(u), ut) * dx
    - inner(vcross(u, w), ut) * dx
    + nu * inner(vcurl(w), ut) * dx
    - inner(p, div(ut)) * dx

    + inner(w, wt) * dx 
    - inner(u, vcurl(wt)) * dx

    - inner(div(u), pt) * dx
)


bcs = [
    DirichletBC(Z.sub(0), 0.0, "on_boundary"),         # ω = 0
    DirichletBC(Z.sub(1), Constant((0.0, 0.0)), "on_boundary")  # u = 0
]

lu = {
    "mat_type": "aij",
    "snes_type": "newtonls",
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}

sp = lu

stepper = TimeStepper(F, butcher_tableau, t, dt, z, bcs=bcs,
                      solver_parameters=sp)

# Time-stepping loop
# time step n 

pvd = VTKFile("output/meevc.pvd")
w_, u_, p_ = z.subfunctions
pvd.write(w_, u_, p_)

# Time loop
while (float(t) < float(T-dt)+1.0e-10):
    t.assign(t+dt)
    stepper.advance()
    
    #QoI
    energy_ = energy(z.sub(1))
    enstrophy_ = enstrophy(z.sub(0))
    print(GREEN % f"t = {float(t):.5f}, energy = {energy_}, enstrophy = {enstrophy_}")
    t.assign(float(t) + float(dt))

    pvd.write(w_, u_, p_, time=float(t))
