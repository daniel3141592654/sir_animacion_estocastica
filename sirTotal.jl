# ============================================================
#  SIMULACIÓN MODELO SIR EN DISCO CON MOVIMIENTO ALEATORIO (Julia)
#  Cada individuo se mueve con pasos gaussianos; se genera un GIF
# ============================================================

using Random
using DataFrames
using CategoricalArrays
using Plots
using Printf
using Dates
using Images

# ---------------- PARÁMETROS DEL MODELO --------------------
R_disco    = 50.0           # Radio del disco
N          = 800            # Población total
r          = 2.0            # Radio de infección (distancia euclidiana)
γ          = 0.05           # Razón de recuperación
I0         = 5              # Número inicial de infectados
n_iter     = 200            # Iteraciones (≈ tiempo)
σ_mov      = 0.3            # Desviación estándar del paso de movimiento
                            # (unidades de distancia por iteración)

Random.seed!(42)

# ---------------- POSICIONES INICIALES EN EL DISCO ---------
# Muestreo uniforme en área dentro del disco
function punto_en_disco(R)
    while true
        x = (2*rand() - 1) * R
        y = (2*rand() - 1) * R
        if x^2 + y^2 <= R^2
            return x, y
        end
    end
end

pos_x = Vector{Float64}(undef, N)
pos_y = Vector{Float64}(undef, N)
for i in 1:N
    pos_x[i], pos_y[i] = punto_en_disco(R_disco)
end

# ---------------- ESTADO INICIAL ---------------------------
estado = categorical(fill("S", N), levels = ["S", "I", "R"])
idx_infectados = randperm(N)[1:I0]
estado[idx_infectados] .= "I"

# ---------------- DATAFRAME (iteración 0) ------------------
T = DataFrame(
    id        = collect(1:N),
    x         = copy(pos_x),
    y         = copy(pos_y),
    estado    = copy(estado),
    iteracion = zeros(Int, N)
)

println("Estado inicial -> S: $(count(==("S"), T.estado)) " *
        "| I: $(count(==("I"), T.estado)) " *
        "| R: $(count(==("R"), T.estado))")

# ---------------- FUNCIÓN DE DISTANCIA ---------------------
function dentro_radio(x1, y1, x2, y2, r)
    d = sqrt((x1 - x2)^2 + (y1 - y2)^2)
    return d < r
end

# ---------------- CONTORNO DEL DISCO (para graficar) -------
θ = range(0, 2π; length = 300)
circ_x = R_disco .* cos.(θ)
circ_y = R_disco .* sin.(θ)

# ---------------- COLORES ----------------------------------
colores = Dict("S" => RGB(0.2, 0.6, 1.0),
               "I" => RGB(1.0, 0.2, 0.2),
               "R" => RGB(0.3, 0.8, 0.3))

# ---------------- CARPETA PARA FRAMES ----------------------
outdir = joinpath(@__DIR__, "animacion_sir_disco")
isdir(outdir) || mkpath(outdir)
# Limpiar frames viejos si existen
for f in readdir(outdir; join = true)
    if endswith(f, ".png"); rm(f); end
end

# ---------------- HISTÓRICO --------------------------------
hist_S = zeros(Int, n_iter + 1)
hist_I = zeros(Int, n_iter + 1)
hist_R = zeros(Int, n_iter + 1)
hist_S[1] = count(==("S"), T.estado)
hist_I[1] = count(==("I"), T.estado)
hist_R[1] = count(==("R"), T.estado)

# ---------------- FUNCIÓN PARA DIBUJAR UN FRAME ------------
function dibujar_frame(T, it, hist_S, hist_I, hist_R, circ_x, circ_y, colores)
    colores_pts = [colores[string(e)] for e in T.estado]
    p = scatter(T.x, T.y, color = colores_pts,
                markersize = 4, markerstrokewidth = 0,
                legend = false, aspect_ratio = :equal,
                xlims = (-R_disco-2, R_disco+2),
                ylims = (-R_disco-2, R_disco+2),
                xlabel = "x", ylabel = "y",
                title = @sprintf("Iter %d  |  S:%d  I:%d  R:%d",
                                 it, hist_S[it+1], hist_I[it+1], hist_R[it+1]))
    plot!(p, circ_x, circ_y, color = :black, lw = 1, linestyle = :dash, label = "")
    return p
end

# ---------------- FRAME INICIAL -----------------------------
frame = dibujar_frame(T, 0, hist_S, hist_I, hist_R, circ_x, circ_y, colores)
savefig(frame, joinpath(outdir, @sprintf("frame_%04d.png", 0)))
println("Frame 0 guardado")

# ---------------- SIMULACIÓN CON MOVIMIENTO ----------------
for it in 1:n_iter
    # --- 1) MOVIMIENTO: desplazamiento gaussiano isotrópico ---
    #     dx, dy ~ N(0, σ_mov), independientes por individuo
    dx = σ_mov .* randn(N)
    dy = σ_mov .* randn(N)

    # Sumamos el desplazamiento a la posición actual
    T.x .+= dx
    T.y .+= dy

    # Reflejamos (rebote) los individuos que se salen del disco
    for i in 1:N
        ρ2 = T.x[i]^2 + T.y[i]^2
        if ρ2 > R_disco^2
            # Proyección de vuelta al borde + reflexión
            ρ = sqrt(ρ2)
            # Normalizamos al borde y "rebotamos" hacia adentro
            T.x[i] = T.x[i] * (R_disco / ρ) * (1 - 1e-6)
            T.y[i] = T.y[i] * (R_disco / ρ) * (1 - 1e-6)
        end
    end

    # --- 2) INFECCIÓN ----------------------------------------
    idx_S = findall(==("S"), T.estado)
    idx_I = findall(==("I"), T.estado)

    nuevos_infectados = Int[]
    for k in idx_S
        infectado = false
        for j in idx_I
            if dentro_radio(T.x[k], T.y[k], T.x[j], T.y[j], r)
                infectado = true
                break
            end
        end
        infectado && push!(nuevos_infectados, k)
    end

    # --- 3) RECUPERACIÓN -------------------------------------
    idx_I_actual = findall(==("I"), T.estado)
    recuperados  = idx_I_actual[rand(length(idx_I_actual)) .< γ]

    # --- 4) ACTUALIZACIÓN DE ESTADOS -------------------------
    T.estado[recuperados]          .= "R"
    T.iteracion[recuperados]       .= it
    T.estado[nuevos_infectados]    .= "I"
    T.iteracion[nuevos_infectados].= it

    # --- 5) HISTÓRICO ----------------------------------------
    hist_S[it+1] = count(==("S"), T.estado)
    hist_I[it+1] = count(==("I"), T.estado)
    hist_R[it+1] = count(==("R"), T.estado)

    # --- 6) GUARDAR FRAME ------------------------------------
    frame = dibujar_frame(T, it, hist_S, hist_I, hist_R, circ_x, circ_y, colores)
    savefig(frame, joinpath(outdir, @sprintf("frame_%04d.png", it)))

    if it % 10 == 0 || it == 1
        @printf("Iter %3d -> S:%5d I:%5d R:%5d\n",
                it, hist_S[it+1], hist_I[it+1], hist_R[it+1])
    end
end

# ---------------- CONSTRUIR EL GIF -------------------------
println("Construyendo GIF...")
archivos_frames = sort(filter(f -> endswith(f, ".png"), readdir(outdir)))
rutas_frames = joinpath.(outdir, archivos_frames)

gif_path = joinpath(outdir, "sir_movimiento.gif")
anim = @animate for ruta in rutas_frames
    img = load(ruta)
    plot(img, axis = nothing, border = :none, legend = false)
end
gif(anim, gif_path, fps = 10)

println("GIF guardado en: ", gif_path)
println("Frames PNG en: ", outdir)
