# Trabalho Final — Inteligência Artificial

Três módulos independentes, cada um com seu próprio menu interativo no terminal:

| Pasta | Tema | Algoritmos |
|---|---|---|
| `desafio/` | Busca em labirinto | BFS, DFS, Dijkstra, A*, Bidirecional |
| `tsp/` | Caixeiro Viajante (metaheurísticas) | AG, PSO, ACO (+ refino 2-opt) |
| `dataset/` | Aprendizado supervisionado (crédito) | Regressão Logística, Árvore, Random Forest, Gradient Boosting |

---

## Requisitos

- **Python 3.10+** (testado em 3.12 / 3.13)

### Bibliotecas

```
numpy
pandas
matplotlib
scikit-learn
icecream
```

Instalação:

```bash
pip install -r requirements.txt
```

ou, diretamente:

```bash
pip install numpy pandas matplotlib scikit-learn icecream
```

Onde cada uma é usada:

| Biblioteca | Módulos | Uso |
|---|---|---|
| `numpy` | desafio, tsp, dataset | matrizes, distâncias, estatísticas |
| `matplotlib` | desafio, tsp, dataset | plotagem do labirinto, rotas e gráficos comparativos |
| `pandas` | dataset | leitura e limpeza da base de crédito |
| `scikit-learn` | dataset | modelos, pipelines, métricas e ajuste de hiperparâmetros |
| `icecream` | todos | depuração (`ic`) |

O restante (`os`, `csv`, `math`, `time`, `random`, `heapq`, `gzip`, `collections`) é biblioteca padrão.

Ambiente virtual (opcional, recomendado):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Como executar

Cada módulo é executado **de dentro da própria pasta** (os imports são relativos ao diretório, ex.: `from mapa import Labirinto`).

### 1. Desafio — busca em labirinto

```bash
cd desafio
python main.py
```

O menu pede, em ordem: mapa (`mapa_7.txt`, `mapa_10.txt`, `mapa_50.txt`, `mapa_256.txt`, `mapa_1000.txt`), algoritmo, tipo de movimento (direcionado / horário / anti-horário / 4 direções) e a fórmula de distância (Manhattan, Euclidiana, Chebyshev, Octile, Minkowski).

Notas:
- Todo movimento custa 1, inclusive a diagonal — por isso a heurística **exata** do A* é a **Chebyshev**.
- A opção `8` roda todos os algoritmos e gera o gráfico comparativo (iterações, casas visitadas, passos).
- `gerador_de_labirinto.py` cria novos mapas aleatórios.
- `htmls/` contém as animações didáticas dos algoritmos (abrir no navegador, não dependem do Python).

Formato do mapa: matriz quadrada onde `0` = parede, `1` = livre e `-1` = alvo.

### 2. TSP — metaheurísticas

```bash
cd tsp
python main.py
```

Menu: instância (`.tsp` da pasta `tsps/`, padrão TSPLIB), métrica de distância, busca local (nenhuma / 2-opt completo / 2-opt por vizinhos), modo e valor de orçamento, e número de repetições.

Notas:
- Semente base `42` — qualquer rodada é reprodutível.
- A opção `8` roda o comparativo com repetições e gráficos; a `9` exporta o último comparativo em CSV (`resultados_<instancia>.csv`).
- Instâncias acima de ~300 cidades disparam aviso: 2-opt completo e ACO ficam lentos.
- `gerador_de_instancia.py` cria instâncias sintéticas.

### 3. Dataset — classificação de crédito

```bash
cd dataset
python main.py
```

Menu: base (`bases/dataset.csv`), tamanho da amostra, classe considerada evento, número de partições, ajuste de hiperparâmetros e regra de limiar (0,50 fixo / máximo F1 / mínimo custo com FN valendo 5× FP).

Notas:
- Coluna alvo: `Y`. Base com ~220 mil linhas — use amostra de 20.000 ou 50.000 para testes rápidos.
- Há um limite de memória de 3 GB (`BaseCredito.LIMITE_MEMORIA_GB`); acima disso o menu exige amostragem.
- Métricas: acurácia, precisão, recall, F1, AUC e KS, além de importância de atributos e tabela de ganhos por faixa.
- Saídas em CSV: `resultados_<base>.csv` e `ganhos_<base>.csv`.

---

## Estrutura

```
trabalho_final_ia/
├── desafio/
│   ├── main.py                  # menu
│   ├── mapa.py                  # classe Labirinto + plotagem
│   ├── algoritmos.py            # classe Teseu (5 buscas)
│   ├── gerador_de_labirinto.py
│   ├── mapa_*.txt
│   └── htmls/                   # animações dos algoritmos
├── tsp/
│   ├── main.py                  # menu
│   ├── instancia.py             # leitura TSPLIB + plotagem
│   ├── metaheuristicas.py       # classe Caixeiro (AG, PSO, ACO, 2-opt)
│   ├── gerador_de_instancia.py
│   └── tsps/                    # instâncias .tsp e ótimos .opt.tour
└── dataset/
    ├── main.py                  # menu
    ├── dados.py                 # classe BaseCredito (carga e limpeza)
    ├── modelos.py               # classe Analista (4 modelos + métricas)
    └── bases/dataset.csv
```
