# Reconhecimento Automático de Acordes em Áudio Musical para Geração de Cifras Utilizando Aprendizado Profundo

TCC de Ciência da Computação da Universidade Federal de São João del-Rei
(UFSJ), 2026. **Autor:** Daniel Luiz A. Marques. **Orientador:** Flávio
Schiavoni. **Coorientador:** Edimilson Batista.

## Sobre o projeto

O sistema realiza reconhecimento automático de acordes (Automatic Chord
Recognition — ACR) e identifica seus intervalos temporais em áudio musical
polifônico, gerando cifras em TXT, CSV, JSON e ABC. Utiliza log-CQT, uma rede
neural convolucional temporal (Convolutional Neural Network — CNN) e o
Transformer bidirecional para reconhecimento de acordes (Bi-Directional
Transformer for Chord Recognition — BTC), com vocabulários de 25 e 169 classes.
A avaliação emprega cinco folds e Weighted Chord Symbol Recall (WCSR) contínua,
ponderada pela duração, com máscaras de validade da referência.
A cifra não determina posições ou digitações no violão.

## Organização

- `src/acr/`: preparação, projeções, representações, modelos, treino, avaliação e cifras.
- `src/`: comandos de execução.
- `configs/`: protocolo definitivo, fontes das partições e relações conhecidas.
- `notebooks/analise_exploratoria.ipynb`: análise consolidada e exemplos sintéticos.
- `tests/`: verificações automatizadas com dados sintéticos.

## Instalação

Foi utilizado Python **3.12.10**. Na raiz do projeto, em PowerShell:

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
```

O último comando instala a versão CPU validada. Para GPU, utilize a distribuição
compatível do PyTorch: https://pytorch.org/get-started/locally/ . O ambiente da
pesquisa utilizou PyTorch 2.14.1+cu130; as demais versões estão em
`requirements.txt`. A inferência com `--device auto` utiliza CUDA quando disponível
e CPU caso contrário. A configuração de treinamento solicita CUDA; para CPU,
altere apenas `device` em uma cópia da configuração e registre essa diferença.
Resultados não são necessariamente idênticos entre dispositivos.

## Conjunto de dados e partições

Obtenha o [Chords1217](https://huggingface.co/datasets/m-a-p/Chords1217) diretamente
da fonte, respeitando o acesso acadêmico condicionado e a licença declarada
CC BY-NC 4.0. Fonogramas, anotações individuais, checkpoints e caches não são
distribuídos neste repositório. Preserve `audio/`, `references_v2/`, `chordlab/`
e os arquivos `Chords1217.train.jsonl`, `.val.jsonl` e `.test.jsonl`.

As partições seguem o ChordFormer, revisão
`77bec5136503c406e34f223f2c9b013f24c80862`. O programa obtém os arquivos
originais diretamente das fontes e confere seus hashes; eles não são
redistribuídos aqui. A validação é reconstruída com RandomState 20190326,
avançando nos cinco pools. A quarentena de grupos conhecidos preserva a
prioridade teste > validação > treino. A lista de pares é uma fonte de relações,
não uma exclusão fixa para todos os folds. Não se presume independência total.

Configure os caminhos; substitua o caminho do dataset pelo seu diretório:

```powershell
$env:CHORDS1217_DIR = 'datasets/chords1217'
$folds = 'experimentos/saidas/folds-chords1217/auditoria-v2'
$prep = 'experimentos/saidas/preparo'
$runs = 'experimentos/saidas/treinos'
python src/preparar_chords1217.py manifest --dataset-dir $env:CHORDS1217_DIR --out experimentos/saidas/base
python src/obter_particoes_acr.py
python src/auditar_folds_chords1217.py --manifest experimentos/saidas/base/manifest.jsonl --dataset-dir $env:CHORDS1217_DIR --out $folds
python src/preparar_experimentos_definitivos.py --manifests $folds --legacy-cache experimentos/saidas/cache-vazio --out $prep
```

`cache-vazio` é apenas um caminho de reaproveitamento opcional; não precisa
existir na primeira preparação. O programa extrai as gravações necessárias
aos treinos/validações. Os manifestos derivados e as saídas são locais e
ignorados pelo Git. Não use teste para escolher parâmetros.

Além dos FLACs, a preparação requer os três JSONL com rótulos e metadados
originais e os JAMS de `references_v2/` para recuperar as relações conhecidas.
Os LABs são parte da coleção, mas não são lidos por esses comandos. O manifesto
base, os cinco manifestos derivados, as máscaras, os alvos, o índice acústico
e os normalizadores são reconstruídos pelos comandos acima; nenhum manifesto
privado pré-computado é necessário. O lock e a política de relações acompanham
`configs/`. Os downloads de partições são verificados por tamanho e SHA-256;
eles não substituem a obtenção autorizada do Chords1217.

## Análise exploratória

```powershell
$env:ACR_FOLDS = $folds
python src/executar_eda.py --out outputs/analise_exploratoria.executado.ipynb
```

O notebook também pode ser aberto no VS Code/Jupyter com o ambiente instalado.
Sem o dataset, executa somente exemplos sintéticos. Com dados, calcula as
estatísticas localmente. Seus outputs podem conter dados restritos: mantenha a
execução em `outputs/`, preservando o notebook distribuído sem saídas.

## Treinamento e inferência

```powershell
python src/experimentos_definitivos.py preflight --config configs/experimentos-definitivos-v1.json --prep $prep --manifests $folds --out $runs
python src/experimentos_definitivos.py run --config configs/experimentos-definitivos-v1.json --prep $prep --manifests $folds --out $runs --models cnn25 --folds 0
python src/reconhecer_acordes.py audio.wav --model cnn25 --run "$runs/cnn25/fold0" --out outputs/cifra --device auto
```

A segunda linha executa apenas CNN25/fold 0. Para todas as configurações e
folds, remova deliberadamente `--models` e `--folds`. O checkpoint selecionado
maximiza WCSR de validação no vocabulário próprio; o primeiro empate é mantido.
A inferência depende de checkpoint compatível obtido por treinamento nesta
versão. Os hashes do pacote verificam código, configuração e pesos.

## Avaliação, baseline e geração de cifras

A avaliação exige os manifestos dos folds, o cache log-CQT preparado, os
normalizadores e os pacotes completos de cada treinamento selecionado
(`best.pt`, `config.json` e `completed.json`). Os hashes devem corresponder
à versão do código e à preparação utilizada no treinamento. Não altere os
fontes entre o treinamento e a avaliação do pacote.

O exemplo anterior treina somente CNN25/fold 0. Para avaliar apenas essa execução:

```powershell
python src/avaliacao_definitiva.py --split test --models cnn25 --folds 0 --manifests $folds --prep $prep --runs $runs --out outputs/avaliacao-cnn25-fold0
```

`--models` e `--folds` aceitam subconjuntos. Em execuções parciais, o resumo
apresenta os resultados por fold, sem consolidação global dos cinco testes.
Também é possível usar `--split val` para avaliar validação. Sem esses filtros,
o comando abaixo exige os 20 treinamentos concluídos e consolida os cinco
testes de cada configuração:

```powershell
python src/avaliacao_definitiva.py --split test --manifests $folds --prep $prep --runs $runs --out outputs/avaliacao
python src/avaliar_baseline_majoritario.py --manifests $folds --output experimentos/saidas/majoritario
python src/gerar_cifra.py eventos.json --out outputs/exportacao
python -m unittest discover -s tests -q
```

A avaliação grava predições, métricas por gravação e `resumo.json`.
O baseline escolhe a classe de maior duração somente no treino de cada fold.
`eventos.json` pode ser uma lista como:

```json
[{"start_time": 0.0, "end_time": 2.0, "chord_str": "C:maj"}]
```

Exemplo sintético produzido pelo exportador, sem gravação ou predição comercial:

```text
Tempos em segundos; X = desconhecido, ? = sem anotação, N.C. = ausência de acorde.
0.0 - 2.0    C
2.0 - 4.0    Am
4.0 - 6.0    G7
```

Cada linha associa o símbolo do acorde ao seu início e término em segundos.

A inferência já exporta os quatro formatos. O ABC deriva notas dos símbolos,
sem transcrever notas executadas ou reconhecer andamento e compasso. Para
avaliar intervalos fornecidos externamente, consulte `python src/avaliar_acr.py --help`.
Destinos existentes são protegidos contra sobrescrita quando indicado pela CLI.

## Resultados

WCSR global de teste, ponderada pela duração. O vocabulário próprio é o de cada
modelo; o domínio comum aplica a projeção conservadora de 25 classes às quatro
configurações. Os domínios próprios têm coberturas diferentes.

| Modelo | WCSR própria | WCSR comum |
|---|---:|---:|
| CNN25 | 74,63% | 74,63% |
| CNN169 | 57,40% | 73,84% |
| BTC25 | 46,52% | 46,52% |
| BTC169 | 47,19% | 61,46% |
| Majority25 | 9,74% | 9,74% |
| Majority169 | 7,54% | 9,74% |

Os baselines majoritários são avaliações complementares realizadas após a defesa.
Não confundir WCSR global com médias por gravação ou por fold.

## Referência acadêmica

MARQUES, Daniel Luiz A. **Reconhecimento Automático de Acordes em Áudio Musical
para Geração de Cifras Utilizando Aprendizado Profundo**. Trabalho de Conclusão
de Curso (Ciência da Computação), Universidade Federal de São João del-Rei, 2026.
O endereço institucional definitivo da monografia será acrescentado quando
estiver disponível.

## Licença e atribuições

Código próprio sob **MIT**, conforme `LICENSE`. Essa licença não se estende
a fonogramas, anotações, arquivos de partições ou dependências de terceiros.
As referências e condições correspondentes estão em `ATRIBUICOES.md`.
