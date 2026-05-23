# Requirements — Rastreamento de Veículos com Segmentação

## REQ-01: Setup de Ambiente
**Description:** Configurar ambiente Python com PyTorch, OpenCV, segmentation_models_pytorch, ByteTrack e dependências.
**Phase:** 1
**Priority:** High

## REQ-02: Pipeline de Vídeo
**Description:** Implementar pipeline de leitura de vídeo com OpenCV — abrir arquivo de vídeo, ler frames sequencialmente, exibir em janela.
**Phase:** 1
**Priority:** High

## REQ-03: Inferência Básica
**Description:** Realizar inferência de segmentação em pelo menos um frame usando modelo carregado.
**Phase:** 1
**Priority:** High

## REQ-04: Estrutura do Projeto
**Description:** Criar estrutura de diretórios organizada: src/, data/inputs, data/outputs, configs/, models/, notebooks/.
**Phase:** 1
**Priority:** Medium

## REQ-05: Entry Point Unificado
**Description:** Script principal (main.py ou run.py) que coordena pipeline completo com argumentos de linha de comando.
**Phase:** 1
**Priority:** Medium

## REQ-06: Modelo Pré-treinado
**Description:** Carregar modelo segmentation_models_pytorch com pesos Cityscapes ou BDD100K.
**Phase:** 2
**Priority:** High

## REQ-07: Segmentação em Tempo Real
**Description:** Aplicar segmentação frame a frame com performance adequada (≥ 5 FPS em hardware razoável).
**Phase:** 2
**Priority:** High

## REQ-08: Pós-processamento
**Description:** Filtrar máscaras por classe (veículos), suavizar, remover ruído.
**Phase:** 2
**Priority:** Medium

## REQ-09: Bounding Boxes
**Description:** Extrair bounding boxes das máscaras de segmentação para alimentar o tracker.
**Phase:** 2
**Priority:** High

## REQ-10: Integração ByteTrack
**Description:** Integrar ByteTrack recebendo detecções do módulo de segmentação.
**Phase:** 3
**Priority:** High

## REQ-11: IDs Únicos
**Description:** Atribuir e manter IDs únicos para cada veículo através dos frames.
**Phase:** 3
**Priority:** High

## REQ-12: Trajetórias
**Description:** Manter histórico de posições (trajetória) para cada ID rastreado.
**Phase:** 3
**Priority:** Medium

## REQ-13: Re-identificação
**Description:** Tratar casos de oclusão temporária e re-identificação de veículos.
**Phase:** 3
**Priority:** Low

## REQ-14: Contagem
**Description:** Contar veículos por minuto, opcionalmente por faixa de tráfego.
**Phase:** 4
**Priority:** High

## REQ-15: Visualização de Trajetórias
**Description:** Desenhar trajetórias dos veículos no vídeo de saída.
**Phase:** 4
**Priority:** High

## REQ-16: Métricas de Fluxo
**Description:** Calcular velocidade média, densidade, e outras métricas de fluxo de tráfego.
**Phase:** 4
**Priority:** Medium

## REQ-17: Dashboard
**Description:** Dashboard ou relatório com métricas consolidadas.
**Phase:** 4
**Priority:** Low
