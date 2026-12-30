# Figure 2 • computational workflow

This diagram summarizes the final study design. The original publication artwork is separate.

```mermaid
flowchart TD
    A[Landsat and ERA5-Land] --> C[Summer composites and samples]
    B[Land cover and terrain] --> C
    C --> D[Verify raster centers and extract windows]
    D --> E[Temporal and blocked evaluation]
    E --> F[Three selected configurations]
    F --> G[Wider blocks and geographic transfer]
    F --> H[Input comparisons and SHAP]
    F --> I[Hot sites and prediction intervals]
    F --> J[2025 development and greening]
    D --> K[Direct forecasts from a 2020 origin]
    K --> L[2021–2025 forecast evaluation]
    C --> M[Annual benchmarks]
    M --> L
    M --> N[2026–2030 projections]
    F --> O[Refit direct models through 2025]
    O --> N
```
