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
N = 100 # Mesh number
nu = Constant(0)

t = Constant(0)
dt = Constant(0.001)
T = 1.0


# Mesh and function space
mesh = PeriodicUnitSquareMesh(N, N)

V = VectorFunctionSpace(mesh, "CG", 2)         
Q = FunctionSpace(mesh, "CG", 1)         
Z = MixedFunctionSpace([V, Q])          

# Manufactured solution for forcing term
x, y = SpatialCoordinate(mesh)

# Initial condition
z = Function(Z)
z_prev = Function(Z)
(u, p) = split(z)
(ut, pt) = TestFunctions(Z)
(up, pp) = split(z_prev)

# initial conditions
rho = Constant(30.0)    
delta = Constant(0.05) 

u1_expr = conditional(y <= 0.5,
                      tanh(rho * (y - 0.25)),
                      tanh(rho * (0.75 - y)))

u2_expr = delta * sin(2 * pi * x)
u_init = as_vector([u1_expr, u2_expr])

z_prev.sub(0).interpolate(u_init)


u_avg = (u + up)/2
p_avg = (p + pp)/2

F = (
    # u
      inner((u - up)/dt, ut) * dx
    + inner(dot(grad(u_avg), u_avg), ut) * dx
    + nu * inner(grad(u), grad(ut)) * dx
    - inner(p_avg, div(ut)) * dx
    # p
    - inner(div(u), pt) * dx
)

lu = {
    "mat_type": "aij",
    "snes_type": "newtonls",
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}

sp = lu
bcs = None
#stepper = TimeStepper(F, butcher_tableau, t, dt, z, bcs=bcs,
#                      solver_parameters=sp)

pb = NonlinearVariationalProblem(F, z, bcs)
time_stepper = NonlinearVariationalSolver(pb, solver_parameters = sp)

pvd = VTKFile("output/classical.pvd")
z.assign(z_prev)
u_, p_ = z.subfunctions
pvd.write(u_, p_, time=float(t))

# Time loop
while (float(t) < float(T-dt)+1.0e-10):
    t.assign(t+dt)
    time_stepper.solve() 
    #QoI
    (u, p) = z.subfunctions
    energy_ = energy(u)
    enstrophy_ = enstrophy(scurl(u))
    dofs = Z.dim()
    print(GREEN % f"t={float(t):.5f}, energy={energy_}, enstrophy={enstrophy_}, dofs={dofs}")
    pvd.write(u_, p_, time=float(t))
    w = Function(Q).interpolate(scurl(u))
    VTKFile("output/vorticity.pvd").write(w, time=float(t))
    z_prev.assign(z)
