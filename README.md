# Remoção de ruído em imagens RTM 3D com 3D U-Net
 
Projeto de machine learning aplicada à geofísica: denoising 3D de uma imagem sísmica **RTM** (migração reversa no tempo) no domínio do ângulo, usando uma **3D U-Net** treinada com dados sintéticos.
 
> Notebook principal: `PROJETO_FINAL.ipynb`
 
## Sumário
 
- [Visão geral](#visão-geral)
- [Como funciona](#como-funciona)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Requisitos](#requisitos)
- [Dados de entrada](#dados-de-entrada)
- [Como executar](#como-executar)
- [Configuração](#configuração)
- [Descrição do código](#descrição-do-código)
- [Resultados](#resultados)
- [Limitações](#limitações)
- [Próximos passos](#próximos-passos)
 
## Visão geral
 
A imagem RTM de entrada é um ADCIG (vetor de Poynting) empilhado até um ângulo de reflexão máximo de 60°. Esse empilhamento causa:
 
- **Borrão:** o espectro se alarga para números de onda baixos (k_normal ∝ cos θ), reduzindo a resolução vertical.
- **Ruído e artefatos:** erros na classificação de ângulo do Poynting geram *speckle*; há *mute* no topo e na base e iluminação limitada.
- **Mergulho limitado:** o filtro de mergulho (~60°, hipótese a partir de `dip60` no nome do arquivo) enfraquece refletores íngremes.
 
Como não existe versão limpa do dado real, o modelo é treinado de forma supervisionada em **pares sintéticos** (entrada degradada, alvo limpo) e depois aplicado ao volume real.
 
## Como funciona
 
```
refletividade ──► operador de degradação ──► entrada (RTM empilhado, ruidoso)
      │                                              │
      └─► operador de banda larga ──► alvo (limpo)   ▼
                                       3D U-Net ◄── treino (L1 + gradiente)
                                              │
                    RTM real ──► inferência em janelas 3D ──► RTM limpo (.bin)
```
 
1. **Fonte de refletividade** (`refletividade_de_velocidade`, `gerar_refletividade`): 80% dos cubos vêm de recortes 64³ da refletividade do modelo de velocidade (Overthrust); 20% de geologia sintética (camadas dobradas, mergulhos, falhas). `r = sinal(∂z ln v) · |∇ ln v|`.
2. **Degradação** (`degradar`, `operador_rtm`): filtro no domínio de Fourier que reproduz o empilhamento de 0 a 60° e o filtro de mergulho, mais *speckle* multiplicativo, ruído colorido, ganho em profundidade, envelope de iluminação e *mute*. O **alvo** é a mesma refletividade em banda larga, em incidência normal.
3. **Treino:** cubos novos são gerados a cada época.
4. **Inferência** (`aplicar_denoising_volume`): janelas 64³ com sobreposição de 32 voxels e peso de Hann, sobre o volume completo.
 
## Estrutura do repositório
 
```
.
├── PROJETO_IA_executado.ipynb   # pipeline completo (dados, modelo, treino, inferência, avaliação)
├── README.md
├── requirements.txt
├── rtm_image_ap90_dip60_mute.bin   # volume RTM 
├── vp_true.bin                     #  modelo de velocidade
├── melhor_modelo_3dunet.pt         # (gerado) melhor checkpoint
└── rtm_limpa_3dunet.bin            # (gerado) RTM processado
```
 
Os arquivos `.bin` e `.pt` são grandes; recomenda-se não versioná-los (`.gitignore`) ou usar Git LFS.
 
## Requisitos
 
- Python 3.9+
- GPU NVIDIA com CUDA (recomendado). Em CPU funciona, porém lento. O treino usa precisão mista (AMP) apenas em GPU.
 
```bash
pip install -r requirements.txt
```
 
Instale o PyTorch conforme sua versão de CUDA: <https://pytorch.org/get-started/locally/>
 
## Dados de entrada
 
Dois volumes binários `float32`, sem cabeçalho, na mesma grade `(NZ, NX, NY) = (101, 201, 201)` e na ordem de memória Fortran (Z é o eixo mais rápido):
 
| Arquivo | Descrição |
|---|---|
| `rtm_image_ap90_dip60_mute.bin` | Imagem RTM real (ADCIG-Poynting empilhado) |
| `vp_true.bin` | Modelo de velocidade (Overthrust). Opcional: sem ele, o treino usa só geologia sintética e a avaliação com gabarito fica indisponível |
 
Os dados utilizados estão incluídos neste repositório. 
## Como executar
 
1. Coloque os `.bin` na pasta do notebook (ou ajuste os caminhos na configuração).
2. Abra `PROJETO.ipynb` e execute as células em ordem (Jupyter ou Colab com GPU).
3. Saídas:
   - `melhor_modelo_3dunet.pt`: pesos com menor perda de validação;
   - `rtm_limpa_3dunet.bin`: volume processado, no mesmo layout da entrada.
 

 
## Configuração
 
Parâmetros na primeira célula de código:
 
| Parâmetro | Valor | Significado |
|---|---|---|
| `NZ, NX, NY` | 101, 201, 201 | Dimensões do volume real |
| `ORDEM_BIN` | `'F'` | Ordem de memória dos `.bin` |
| `ANGULO_REFLEXAO_MAX` | 60.0 | Ângulo de reflexão máximo empilhado |
| `DIP_MAX` | 60.0 | Limite de mergulho do filtro (hipótese a partir do nome do arquivo) |
| `F_DOM_REAL` | (0.065, 0.095) | Faixa de \|k\| dominante do RTM real (ciclos/amostra) |
| `PROB_VELOCIDADE` | 0.8 | Fração de cubos vinda do modelo de velocidade |
| `DIM_CUBO` | 64 | Tamanho do cubo de treino |
| `NIVEIS`, `BASE_FILTROS` | 3, 16 | Profundidade e largura da U-Net |
| `BATCH_SIZE` | 4 | Tamanho do lote |
| `EPOCAS` | 40 | Épocas de treino |
| `AMOSTRAS_EPOCA` | 200 | Cubos novos por época |
| `AMOSTRAS_VAL` | 16 | Cubos fixos de validação |
| `LR_MAX` | 2e-3 | Taxa de aprendizado máxima (OneCycle) |
| `PESO_GRAD` | 0.5 | Peso da perda de gradiente |
| `SEED` | 42 | Semente aleatória |
 
## Descrição do código
 
| Bloco do notebook | Funções / classes | Papel |
|---|---|---|
| E/S de volumes | `carregar_volume_bin`, `salvar_volume_bin` | Leitura e escrita de `.bin` com teste de ida e volta (garante o mesmo layout) |
| Gerador sintético | `operador_rtm`, `gerar_refletividade`, `envelope_iluminacao`, `degradar`, `gerar_cubo_sintetico` | Constrói refletividade e o par (entrada, alvo) |
| Refletividade do modelo | `refletividade_de_velocidade`, `recortar_refletividade`, `gerar_amostra` | Recortes 64³ com flips em X/Y e troca X↔Y (Z nunca é invertido) |
| Diagnóstico | `espectros` | Compara espectros do real × sintético |
| Dataset | `Seismic3DDataset` | Gera cubos na hora; `fixo=True` para validação reprodutível |
| Modelo | `BlocoConv3D`, `UNet3D` | 3D U-Net residual |
| Perda e métricas | `perda_composta`, `corr`, `avaliar` | L1 + gradiente, correlação, baseline |
| Treino | loop de treino | AdamW + OneCycleLR, AMP, corte de gradiente, checkpoint |
| Inferência | `aplicar_denoising_volume` | Janelas 64³ com Hann, escala global, *mute* preservado |
| Visualização | `comparar` | Original × processado × removido em 3 cortes |
| Avaliação com gabarito | célula final | Correlação com a refletividade do modelo |
 
### Arquitetura
 
- 3 níveis de codificação com 16, 32 e 64 filtros e gargalo de 128 (≈ 1,40 M de parâmetros).
- Blocos `Conv3D 3×3×3 → GroupNorm → SiLU` (duas vezes), `MaxPool3d` na descida e `ConvTranspose3d` na subida, com conexões de salto.
- **Saída residual:** `saída = x + correção`; a última camada é inicializada em zero, então a rede começa como identidade.
- **Perda:** `L1(pred, alvo) + 0,5 · L1(∇pred, ∇alvo)`, o termo de gradiente preserva a nitidez dos refletores.
 
### Validação
 
Os cubos de validação vêm exclusivamente de uma faixa de X nunca usada no treino (`X_VAL`), com sementes fixas.
 
## Resultados
 
Validação em cubos sintéticos não vistos (16 cubos):
 
| Métrica | Baseline (saída = entrada) | 3D U-Net |
|---|---|---|
| L1 | 0,1218 | **0,0466** |
| Correlação com o alvo | 0,729 | **0,937** |
 
Perda de validação: 0,132 (época 1) → 0,059 (época 40); baseline 0,150.
 
No RTM real, usando a refletividade do modelo de velocidade como gabarito aproximado (região iluminada, 21% do volume):
 
| | Correlação |
|---|---|
| RTM original | 0,008 |
| RTM processado | 0,011 |
 
## Limitações
 
- **Gap sintético → real:** o ganho no dado real é pequeno (Δ = +0,003) e, em algumas seções, o painel "removido" contém energia coerente, indício de que parte do sinal foi removida. Também há artefato de borda no corte Z×Y.
- **Validação não independente:** treino e validação usam recortes do mesmo modelo Overthrust (regiões de X distintas) e o RTM real foi migrado a partir desse mesmo modelo.
- O gabarito do dado real (refletividade do modelo) é aproximado, e a correlação é calculada apenas na região iluminada.
 
 
 
 
Júlia Alanne Silvino dos Santos
 
