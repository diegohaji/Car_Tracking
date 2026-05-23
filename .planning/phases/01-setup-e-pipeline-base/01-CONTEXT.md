# Phase 1: Setup e Pipeline Base - Context

**Gathered:** 2026-05-23
**Status:** Ready for planning

<domain>
## Phase Boundary

Setup do projeto, estrutura de diretórios, pipeline de vídeo com OpenCV, inferência básica com segmentation_models_pytorch, Walking Skeleton end-to-end que lê um vídeo, segmenta veículos, conta e exibe resultado.

</domain>

<decisions>
## Implementation Decisions

### Pipeline Architecture
- **D-01:** Pipeline síncrono (loop frame-a-frame com `while(cap.isOpened())`)
- **D-02:** Exit automático ao fim do vídeo (sem loop contínuo)
- **D-03:** Saída dupla: janela OpenCV ao vivo + vídeo de saída (cv2.VideoWriter)
- **D-04:** Progresso: barra tqdm no terminal + logs periódicos com timestamp/frame/FPS
- **D-05:** Pausa/retomada com tecla Espaço durante exibição
- **D-06:** Flag `--skip N` para processar 1 frame a cada N
- **D-07:** CLI com argparse (stdlib Python)
- **D-08:** Log em arquivo (.log) + console simultaneamente
- **D-09:** Erro: abortar pipeline (fail-fast), não pular frames

### Modelo de Segmentação
- **D-10:** Architecture FPN (Feature Pyramid Network) do segmentation_models_pytorch
- **D-11:** Dataset de pesos: BDD100K
- **D-12:** Encoder backbone: ResNet-50 na Fase 1 (Walking Skeleton). Migrar para ResNeXt-101 na Fase 2 (otimização de performance)
- **D-13:** Classes segmentadas: apenas 'car' (classe veículo mais comum no BDD100K)
- **D-14:** Input size: 512x512
- **D-15:** Modelo carregado uma vez no início, reutilizado em todos os frames
- **D-16:** Device: GPU (CUDA) se `torch.cuda.is_available()`, fallback CPU

### Estrutura de Diretórios
- **D-17:** Organização por camada: `src/pipeline/`, `src/segmentation/`, `src/tracking/`, `src/analysis/`, `src/utils/`
- **D-18:** Pastas na raiz: `configs/`, `data/inputs/`, `data/outputs/`, `models/`, `notebooks/`
- **D-19:** Pacote Python instalável (`pyproject.toml` + `pip install -e .`)
- **D-20:** `notebooks/` na raiz para experimentação Jupyter

### Formato de Configuração
- **D-21:** Arquivo de configuração em YAML
- **D-22:** Hierarquia: CLI args sobrescrevem YAML (argparse + PyYAML)
- **D-23:** Config completa com seções: `video` (path, skip, resize), `model` (path, device, input_size, classes), `output` (dir, format, log), `pipeline` (on_error)
- **D-24:** Config padrão em `configs/default.yaml`

### Walking Skeleton Output
- **D-25:** Saída: frame processado com máscara de segmentação sobreposta + contagem de veículos
- **D-26:** Contador estilizado (semi-transparent background + texto com `cv2.putText()`)
- **D-27:** Relatório JSON ao final: total de veículos detectados, frames processados, FPS médio, duração do vídeo

### the agent's Discretion
- Nomes específicos de arquivos e módulos Python
- Cores e estilo visual do overlay (contador, máscara)
- Estrutura exata do pyproject.toml e dependências
- Formato do relatório JSON (campos específicos além dos listados)

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project Requirements
- `.planning/REQUIREMENTS.md` — Phase 1 requirements: REQ-01 a REQ-05
- `.planning/ROADMAP.md` — Phase definitions, dependencies, and goals

### No external specs
No external specs — requirements fully captured in decisions above.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- Projeto novo — nenhum código existente. Todas as decisões de implementação estão nas seções acima.

### Established Patterns
- N/A — primeiro fase do projeto.

### Integration Points
- Pipeline de vídeo será o ponto central de integração entre módulos futuros (Fase 2: segmentação, Fase 3: tracking, Fase 4: análise).

</code_context>

<specifics>
## Specific Ideas

- Walking Skeleton deve ser executável de ponta a ponta: `python run.py --video data/inputs/traffic.mp4`
- Pipeline modular desde o início para facilitar adição de novos módulos em fases futuras

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 1-Setup e Pipeline Base*
*Context gathered: 2026-05-23*
