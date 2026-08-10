import streamlit as st
import pandas as pd
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURACIÓN
# ============================================================

st.set_page_config(
    page_title="Recomendador Inteligente Multimodal",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# RUTAS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

FAISS_PATH = MODEL_DIR / "product_index_e5.faiss"


# ============================================================
# ESTILOS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    .product-card {
        border: 1px solid #ddd;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 15px;
        background-color: white;
    }

    .similarity {
        font-weight: 600;
        font-size: 1.05rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🛍️ Recomendador Inteligente Multimodal</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Sistema de recomendación basado en embeddings semánticos
    y búsqueda de similitud mediante FAISS.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Configuración")

    top_k = st.slider(
        "Número de recomendaciones",
        min_value=3,
        max_value=20,
        value=5,
        step=1,
    )

    st.divider()

    st.markdown("### 📊 Modelo")

    st.write("Embeddings: E5")
    st.write("Modelo: e5-base-v2")
    st.write("Dimensión: 768")
    st.write("Índice: FAISS")
    st.write("Productos indexados: 1,306,951")


# ============================================================
# CARGAR MODELO
# ============================================================

@st.cache_resource(show_spinner=False)
def load_embedding_model():

    model = SentenceTransformer(
        "intfloat/e5-base-v2",
        device="cpu",
    )

    return model


# ============================================================
# CARGAR FAISS
# ============================================================

@st.cache_resource(show_spinner=False)
def load_faiss_index():

    if not FAISS_PATH.exists():

        raise FileNotFoundError(
            f"No se encontró el índice FAISS:\n{FAISS_PATH}"
        )

    index = faiss.read_index(
        str(FAISS_PATH)
    )

    return index


# ============================================================
# CARGAR METADATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_metadata():

    candidates = []

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    if DATA_DIR.exists():

        candidates.extend(
            DATA_DIR.rglob("*.parquet")
        )

        candidates.extend(
            DATA_DIR.rglob("*.csv")
        )

    # --------------------------------------------------------
    # MODELS
    # --------------------------------------------------------

    if MODEL_DIR.exists():

        candidates.extend(
            MODEL_DIR.rglob("*.parquet")
        )

        candidates.extend(
            MODEL_DIR.rglob("*.csv")
        )

    if not candidates:

        return None, None

    # --------------------------------------------------------
    # PRIORIZAR ARCHIVOS DE PRODUCTOS
    # --------------------------------------------------------

    priority = []

    for file in candidates:

        name = file.name.lower()

        score = 0

        if "product" in name:
            score += 5

        if "products" in name:
            score += 5

        if "metadata" in name:
            score += 5

        if "feature" in name:
            score += 3

        priority.append(
            (score, file)
        )

    priority.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    # --------------------------------------------------------
    # CARGAR
    # --------------------------------------------------------

    for _, file in priority:

        try:

            if file.suffix.lower() == ".parquet":

                df = pd.read_parquet(file)

            else:

                df = pd.read_csv(file)

            if len(df) == 0:
                continue

            return df, file

        except Exception:

            continue

    return None, None


# ============================================================
# GENERAR EMBEDDING DE QUERY
# ============================================================

def encode_query(
    query,
    model,
):

    text = f"query: {query}"

    embedding = model.encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    embedding = np.asarray(
        embedding,
        dtype="float32",
    )

    return embedding


# ============================================================
# BÚSQUEDA
# ============================================================

def search_products(
    query,
    model,
    index,
    k=5,
):

    query_embedding = encode_query(
        query,
        model,
    )

    if query_embedding.shape[1] != index.d:

        raise ValueError(
            f"Dimensiones incompatibles: "
            f"query={query_embedding.shape[1]}, "
            f"FAISS={index.d}"
        )

    distances, indices = index.search(
        query_embedding,
        k,
    )

    return distances[0], indices[0]


# ============================================================
# IDENTIFICAR COLUMNAS
# ============================================================

def find_column(
    df,
    possible_names,
):

    if df is None:
        return None

    columns_lower = {
        str(col).lower(): col
        for col in df.columns
    }

    for name in possible_names:

        if name.lower() in columns_lower:

            return columns_lower[name.lower()]

    return None


# ============================================================
# MOSTRAR RESULTADOS
# ============================================================

def display_results(
    distances,
    indices,
    metadata,
):

    product_id_col = find_column(
        metadata,
        [
            "product_id",
            "productid",
            "id",
            "sku",
        ],
    )

    title_col = find_column(
        metadata,
        [
            "title",
            "product_title",
            "name",
            "product_name",
            "description",
        ],
    )

    category_col = find_column(
        metadata,
        [
            "category",
            "product_category",
            "category_name",
        ],
    )

    # --------------------------------------------------------
    # RESULTADOS
    # --------------------------------------------------------

    for rank, (
        distance,
        idx,
    ) in enumerate(
        zip(distances, indices),
        start=1,
    ):

        if idx < 0:
            continue

        st.markdown(
            f"### #{rank}"
        )

        # ====================================================
        # INFORMACIÓN
        # ====================================================

        if (
            metadata is not None
            and idx < len(metadata)
        ):

            row = metadata.iloc[idx]

            if title_col is not None:

                st.write(
                    f"**{row[title_col]}**"
                )

            if product_id_col is not None:

                st.write(
                    f"Product ID: "
                    f"`{row[product_id_col]}`"
                )

            if category_col is not None:

                st.write(
                    f"Categoría: "
                    f"{row[category_col]}"
                )

        else:

            st.write(
                f"Índice FAISS: `{idx}`"
            )

        # ====================================================
        # SIMILITUD
        # ====================================================

        st.markdown(
            f"""
            <div class="similarity">
            ⭐ Similitud: {distance:.4f}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()


# ============================================================
# INPUT
# ============================================================

query = st.text_input(
    "🔎 ¿Qué producto estás buscando?",
    placeholder=(
        "Ejemplo: Panasonic FVVQ WhisperCeiling "
        "ceiling mounted fan"
    ),
)


search = st.button(
    "🔍 Buscar productos",
    type="primary",
    use_container_width=True,
)


# ============================================================
# EJECUTAR RECOMENDACIÓN
# ============================================================

if search:

    query = query.strip()

    if not query:

        st.warning(
            "Escribe una descripción del producto."
        )

        st.stop()

    try:

        # ----------------------------------------------------
        # MODELO
        # ----------------------------------------------------

        with st.spinner(
            "Cargando modelo de embeddings..."
        ):

            model = load_embedding_model()


        # ----------------------------------------------------
        # FAISS
        # ----------------------------------------------------

        with st.spinner(
            "Cargando índice FAISS..."
        ):

            index = load_faiss_index()


        # ----------------------------------------------------
        # METADATA
        # ----------------------------------------------------

        with st.spinner(
            "Cargando metadata..."
        ):

            metadata, metadata_path = load_metadata()


        # ----------------------------------------------------
        # BÚSQUEDA
        # ----------------------------------------------------

        with st.spinner(
            "Buscando productos similares..."
        ):

            distances, indices = search_products(
                query,
                model,
                index,
                k=top_k,
            )


        # ----------------------------------------------------
        # RESULTADOS
        # ----------------------------------------------------

        st.success(
            f"Se encontraron "
            f"{len(indices)} recomendaciones."
        )

        st.subheader(
            "🎯 Productos recomendados"
        )

        st.caption(
            f'Consulta: "{query}"'
        )

        if metadata_path is not None:

            st.caption(
                f"Metadata: "
                f"{metadata_path.name}"
            )

        display_results(
            distances,
            indices,
            metadata,
        )


    # ========================================================
    # ERRORES
    # ========================================================

    except MemoryError:

        st.error(
            """
            No hay suficiente memoria RAM para cargar
            el índice FAISS de 3.74 GB.

            Cierra otras aplicaciones y vuelve a intentar.
            """
        )


    except Exception as e:

        st.error(
            f"Error durante la recomendación: {e}"
        )

        with st.expander(
            "🔧 Detalles técnicos"
        ):

            st.exception(e)