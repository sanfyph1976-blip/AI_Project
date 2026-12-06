"""Sistema de recomendacion de productos con vecinos mas cercanos."""

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# Cada fila representa a una persona y su categoria de producto preferida.
datos_usuarios = pd.DataFrame(
    [
        # Perfiles interesados principalmente en tecnologia.
        (19, 900, 2, "tecnologia"),
        (22, 1200, 3, "tecnologia"),
        (25, 1500, 4, "tecnologia"),
        (28, 1100, 2, "tecnologia"),
        (31, 1800, 5, "tecnologia"),
        (34, 1400, 3, "tecnologia"),
        (37, 2000, 4, "tecnologia"),
        (40, 1600, 5, "tecnologia"),
        (23, 700, 2, "tecnologia"),
        (29, 1300, 4, "tecnologia"),
        # Perfiles interesados principalmente en productos para el hogar.
        (35, 800, 4, "hogar"),
        (42, 1000, 5, "hogar"),
        (48, 1300, 6, "hogar"),
        (53, 900, 4, "hogar"),
        (60, 1500, 7, "hogar"),
        (45, 700, 3, "hogar"),
        (38, 1100, 5, "hogar"),
        (57, 1200, 6, "hogar"),
        (50, 850, 5, "hogar"),
        (63, 1400, 7, "hogar"),
        # Perfiles interesados principalmente en articulos deportivos.
        (18, 500, 3, "deportes"),
        (21, 650, 4, "deportes"),
        (24, 800, 5, "deportes"),
        (27, 600, 4, "deportes"),
        (30, 900, 6, "deportes"),
        (33, 750, 5, "deportes"),
        (36, 1000, 6, "deportes"),
        (40, 550, 3, "deportes"),
        (26, 450, 2, "deportes"),
        (32, 850, 4, "deportes"),
        # Perfiles interesados principalmente en libros.
        (20, 250, 5, "libros"),
        (28, 350, 6, "libros"),
        (36, 400, 7, "libros"),
        (44, 300, 6, "libros"),
        (52, 450, 8, "libros"),
        (61, 350, 7, "libros"),
        (70, 500, 8, "libros"),
        (33, 200, 4, "libros"),
        (47, 400, 7, "libros"),
        (56, 250, 5, "libros"),
    ],
    columns=["edad", "presupuesto_mensual", "compras_mensuales", "categoria"],
)

# Catalogo de ejemplo con precios expresados en una misma moneda.
catalogo_productos = pd.DataFrame(
    [
        ("Audifonos inalambricos", "tecnologia", 120),
        ("Teclado mecanico", "tecnologia", 85),
        ("Monitor HD", "tecnologia", 240),
        ("Cargador portatil", "tecnologia", 45),
        ("Lampara de escritorio", "hogar", 35),
        ("Organizador modular", "hogar", 55),
        ("Licuadora compacta", "hogar", 90),
        ("Set de sabanas", "hogar", 70),
        ("Botella deportiva", "deportes", 25),
        ("Banda elastica", "deportes", 20),
        ("Mat de yoga", "deportes", 40),
        ("Mancuernas ajustables", "deportes", 110),
        ("Novela de misterio", "libros", 18),
        ("Libro de cocina", "libros", 25),
        ("Guia de ciencia", "libros", 22),
        ("Cuaderno de lectura", "libros", 12),
    ],
    columns=["producto", "categoria", "precio"],
)

# Estas columnas son las caracteristicas numericas que recibe el clasificador.
CARACTERISTICAS = ["edad", "presupuesto_mensual", "compras_mensuales"]


def entrenar_modelo():
    """Entrena el clasificador y devuelve el modelo y su precision de prueba."""
    # Separa las caracteristicas de entrada de la categoria que se quiere predecir.
    caracteristicas = datos_usuarios[CARACTERISTICAS]
    etiquetas = datos_usuarios["categoria"]

    # Reserva datos que el modelo no vera durante la evaluacion de precision.
    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = train_test_split(
        caracteristicas,
        etiquetas,
        test_size=0.25,
        random_state=42,
        stratify=etiquetas,
    )

    # Escala las variables para que sus diferentes unidades no sesguen las distancias.
    modelo = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=3),
    )

    # Entrena con la particion de entrenamiento y mide el acierto con datos reservados.
    modelo.fit(x_entrenamiento, y_entrenamiento)
    predicciones = modelo.predict(x_prueba)
    precision = accuracy_score(y_prueba, predicciones)

    # Reentrena con todos los ejemplos para aprovecharlos al hacer recomendaciones.
    modelo.fit(caracteristicas, etiquetas)
    return modelo, precision


_modelo_recomendacion = None


def recomendar_productos(
    edad,
    presupuesto_mensual,
    compras_mensuales,
    cantidad=3,
):
    """Predice una categoria y devuelve productos de ella que caben en el presupuesto."""
    # Verifica las entradas antes de pasarlas al modelo o usarlas en el catalogo.
    if edad <= 0 or presupuesto_mensual < 0 or compras_mensuales < 0:
        raise ValueError("La edad debe ser positiva y los demas valores no negativos.")
    if cantidad <= 0:
        raise ValueError("La cantidad de recomendaciones debe ser positiva.")

    # Entrena el modelo la primera vez que se solicita una recomendacion.
    global _modelo_recomendacion
    if _modelo_recomendacion is None:
        _modelo_recomendacion, _ = entrenar_modelo()

    # Predice la categoria preferida a partir del perfil proporcionado.
    perfil = pd.DataFrame(
        [[edad, presupuesto_mensual, compras_mensuales]],
        columns=CARACTERISTICAS,
    )
    categoria_predicha = _modelo_recomendacion.predict(perfil)[0]

    # Filtra el catalogo por categoria y presupuesto, ordenando por precio.
    recomendaciones = catalogo_productos[
        (catalogo_productos["categoria"] == categoria_predicha)
        & (catalogo_productos["precio"] <= presupuesto_mensual)
    ]
    return recomendaciones.sort_values("precio").head(cantidad).reset_index(drop=True)


if __name__ == "__main__":
    # Entrena y muestra la precision medida en el conjunto de prueba.
    _modelo_recomendacion, precision_modelo = entrenar_modelo()
    print(f"Precision del modelo: {precision_modelo:.2%}")

    # Demuestra como obtener recomendaciones para un perfil ficticio.
    resultado = recomendar_productos(
        edad=29,
        presupuesto_mensual=200,
        compras_mensuales=3,
        cantidad=3,
    )
    print("\nProductos recomendados:")
    print(resultado.to_string(index=False))