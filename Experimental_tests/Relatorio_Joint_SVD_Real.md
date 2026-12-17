# Relatório: SVD conjunta dos caminhos secundário e de *feedback* com dados reais

*Documento de trabalho. Script: `Joint_SVD_Real.py` (malha fechada: `ActiveControl_Python/Main_ActiveControl_SVD.py`); descrição do código: `Joint_SVD_Real.md`; figuras em `figs/`.*

## 1. Objetivo

Verificar se a SVD conjunta, já testada em simulação
(`SVD_Compression/ActiveControl_Python/Joint_SVD_Paths.py`), também funciona com
os caminhos identificados num ensaio real da viga.

Na SVD conjunta, os dois caminhos compartilham as bases U e V, e cada caminho
guarda só um núcleo pequeno (r × r):

X_s ≈ U M_s Vᵀ e X_f ≈ U M_f Vᵀ.

A ideia de comprimir várias respostas ao impulso com bases comuns vem de
Jalmby et al.
[Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, PDF p. 4, Eq. (9)].

## 2. Ensaio e identificação

- **Ensaio:** `testO1_1_3010_1318.feather`, com fs ≈ 416 Hz e 122 s de dados.
- **Excitação:** ruído no atuador DAC1.
- **Caminho secundário (S):** DAC1 → acelerômetro IMU2, posição superior.
- **Caminho de *feedback* (F):** DAC1 → acelerômetro IMU1, posição inferior.
- **Identificação:** FIR-NLMS (`ActVibModules`) com 8000 coeficientes (19,2 s),
  em uma única passada sobre os dados.

O passo μ foi escolhido por varredura, pelo NMSE da saída prevista:

| μ | 0,3 | **0,4** | 0,5 | 0,6 |
|---|---|---|---|---|
| NMSE S / F (dB) | −11,28 / −11,45 | **−11,91 / −12,22** | −11,94 / −12,28 | −11,77 / −12,12 |

- **μ pequeno:** o filtro não converge numa passada.
- **μ grande:** o desajuste cresce, pois o excesso de MSE é proporcional a μ
  [Artigos/Signal_Processing/Adaptive_Filtering.pdf, p. 92, Eq. (3.49)].
- **Escolha:** μ = 0,4. Os passos 0,4 e 0,5 dão NMSE praticamente iguais
  (diferença de até 0,06 dB).

## 3. Metodologia aplicada (`methodology.py`)

**Modos e posto.** Foram encontradas 3 ressonâncias, em 4,94, 31,93 e 88,7 Hz, as
mesmas nos dois caminhos. Pela regra da metodologia, o posto é r = 2 × 3 = **6**,
porque cada modo é um par de polos complexos conjugados.

**Comprimento (5 % de acomodação).** O modo de 5 Hz define o comprimento. Sua
banda de −3 dB tem cerca de um *bin* da FFT de largura, então o amortecimento pelo
método de meia potência depende do próprio tamanho do FIR:

| Tamanho do FIR | ζ em 5 Hz (meia potência) | Comprimento de 5 % |
|---|---|---|
| 2500 | 0,0140 | 4851 |
| 6000 | 0,0052 | 7667 |
| 8000 | 0,0029 | 13952 |

(valores refeitos em 2026-12-13 com μ = 0,4; o comprimento de 5 % é o maior entre os 3 modos; com 8000 coeficientes, o *bin* da
FFT é de 0,052 Hz, maior que a banda de meia potência do modo de 5 Hz, ~0,028 Hz.)

Pela envoltória da resposta ao impulso, ζ ≈ 0,0024 em 5 Hz, o que exigiria cerca
de 40 s (~16700 coeficientes). Por isso, o número de coeficientes foi definido
pelo patamar de 5 % do **segundo modo (31,93 Hz): 17,49 s → N = 7275**, que cabe
nos 8000 coeficientes identificados. O modo de 5 Hz é truncado antes de chegar
a 5 %.

## 4. Head e tail

**Comprimento da *head*.** As primeiras amostras da resposta não seguem a soma de
exponenciais dos modos. Elas incluem o atraso de transporte (h[0] pequeno nos dois
caminhos: cerca de 12 % do maior |h| em S e 5 % em F) e componentes rápidas. Essas amostras ficam num FIR direto,
a *head*, e a SVD é aplicada só à *tail*.

Na simulação, d = 2 era exato. Nos dados reais:

- testando d = 0 a 20, o erro com r = 6 cai até d ≈ 6 e depois fica estável;
- foi adotado **n_delay = 8 amostras** (19,2 ms), igual para os dois caminhos,
  já que U e V são compartilhados;
- o ganho em relação a d = 2 é de 3,4 dB em S e 2,0 dB em F (SVD conjunta), ou
  seja, manter as primeiras amostras na *head* faz diferença.

Figura: `figs/Real_head_length.pdf`.

**Dois valores singulares por modo.** Uma soma de m senoides amortecidas,
reorganizada em matriz, "will have rank 2m_s"
[Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, p. 851, Sec. II].

Na matriz empilhada R × C, os dois valores singulares de um modo não saem iguais.
Na matriz de Hankel da *tail* (1000 × 6269), cada modo aparece como um par quase
igual. A FFT da componente reconstruída de cada par (média nas antidiagonais,
[Artigos/Signal_Processing/SSA_for_time_series.pdf, p. 12–13, Sec. 2.1.1, Eq. (2.4)])
mostra qual ressonância o par carrega:

| Par | S (σ/σ1) | F (σ/σ1) | Frequência |
|---|---|---|---|
| σ1, σ2 | 1,000; 0,997 | 1,000; 0,997 | 31,9 Hz |
| σ3, σ4 | 0,454; 0,453 | 0,421; 0,420 | 88,6 Hz |
| σ5, σ6 | 0,369; 0,365 | 0,104; 0,103 | 4,95 Hz |
| σ7, σ8 (fora do modelo) | 0,048; 0,048 | 0,045; 0,045 | 88,7 Hz |

- **Os 3 modos do modelo** aparecem como pares nítidos nos dois caminhos.
- **O modo de 5 Hz é fraco no *feedback*:** em F, seu par (0,104) é bem menor
  que em S (0,369), mas fica bem acima do 4º par (0,045).
- **4º par:** cerca de 5 % de σ1, na mesma frequência do modo de 88,7 Hz nos dois
  caminhos (cerca de 9 vezes abaixo do par principal desse modo). Um segundo par
  na mesma frequência indica que esse modo não é exatamente uma única senoide
  amortecida. Minha interpretação, não verificada: amortecimento que varia ao
  longo do ensaio ou dois modos muito próximos.

Figura: `figs/Real_Hankel_pairs.pdf`.

## 5. Resultados: SVD individual × SVD conjunta (r = 6)

N = 7275 (5 % do segundo modo). A matriz da *tail* tem 92 × 79 amostras. Com a
*head* de 8 amostras, o filtro completo tem 7276 coeficientes.

**Precisão:**

| | Erro relativo dos coef. S / F | NMSE da saída S / F |
|---|---|---|
| FIR completo (7276) | 0 / 0 | −11,73 / −12,14 dB |
| SVD individual | 0,040 / 0,040 | −11,69 / −12,09 dB |
| SVD conjunta | 0,042 / 0,042 | −11,69 / −12,08 dB |

**Recursos (os dois caminhos juntos, métrica da metodologia):**

| | Memória | Coeficientes | Operações | Compressão mem. / coef. / op. |
|---|---|---|---|---|
| FIR | 29104 | 14552 | 29102 | — |
| SVD individual | 17882 | 2068 | 4146 | 38,6 / 85,8 / 85,8 % |
| SVD conjunta | 16928 | **1114** | 4278 | 41,8 / **92,3** / 85,3 % |

Principais pontos:

1. **A SVD conjunta funciona com os dados reais.** O NMSE da saída é praticamente
   igual ao da SVD individual (diferença ≤ 0,01 dB) e fica cerca de 0,04–0,06 dB
   pior que o do FIR completo.
2. **A conjunta usa quase metade dos coeficientes da individual** (1114 contra
   2068). Em relação aos dois FIRs, isso é uma compressão de 92,3 %. As operações
   aumentam pouco (+3 %), por causa dos núcleos 6 × 6.
3. **O erro dos coeficientes é um pouco maior na conjunta** (0,042 contra 0,040
   nos dois caminhos), o que não aparece no NMSE da saída.
4. **Ângulos principais entre os subespaços de posto 6 de S e F:**
   - U: 8,0°, 4,5°, 1,6°, 1,0°, 0,9°, 0,7°;
   - V: 3,0°, 2,5°, 1,2°, 0,9°, 0,6°, 0,4°.

   Um ângulo de 0° indica uma direção presente nos dois subespaços, e um de 90°,
   uma direção ortogonal a todo o outro subespaço; cos²θ é a fração da energia
   dessa direção que está no outro subespaço. As seis direções são comuns:
   cos²θ ≥ 0,98 em U e ≥ 0,99 em V. Na matriz empilhada de F, σ5 e σ6 (0,083;
   0,079) ficam bem acima de σ7 e σ8 (0,023; 0,020), então as direções do modo
   de 5 Hz são bem definidas mesmo nesse caminho. Os ângulos de V são menores
   que os de U, como Jalmby et al. observaram para receptores próximos
   [Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, p. 852, Sec. II; p. 854, Fig. 3].
5. **Com o mesmo número de coeficientes, a conjunta tem menor erro.** Na curva de
   erro × coeficientes (`figs/Real_Joint_nonshared.pdf`), a conjunta fica abaixo
   da individual nos dois caminhos.

Figuras: `figs/Real_Joint_S_values.pdf`, `figs/Real_Joint_freq_error.pdf` e
`figs/Real_Joint_nonshared.pdf`.

## 6. Piso de ruído da identificação

**Método.** A identificação é repetida com 250 coeficientes **não causais**, com
a entrada adiantada em 250 amostras. Usa o mesmo NLMS: uma passada, μ = 0,4 e a
mesma média de 5 s.

- Os caminhos são causais e o ensaio é em malha aberta, então o valor verdadeiro
  desses coeficientes é zero. O que eles contêm é só o ruído de estimação.
- A entrada é praticamente branca, então esse ruído tem quase a mesma variância
  em todos os coeficientes. Para o LMS com entrada branca, a covariância do erro
  dos coeficientes é proporcional à identidade
  [Artigos/Signal_Processing/Adaptive_Filtering.pdf, p. 603, Eq. (15.52)].
- Com isso, a energia de ruído do FIR de 7276 coeficientes é estimada como
  7276 × média(coef. não causais²).
- Com 250 coeficientes, o próprio piso tem incerteza de cerca de ±0,4 dB.

**Energia total (relativa a ‖h‖²):**

| | SVD individual | SVD conjunta | Piso de ruído |
|---|---|---|---|
| Secundário | −28,0 dB | −27,6 dB | **−17,8 dB** |
| *Feedback* | −28,1 dB | −27,6 dB | **−17,7 dB** |

- Nos dois caminhos, o erro das duas compressões fica **abaixo do piso de ruído**.
  A folga é de 9,8 a 10,3 dB (9,8 dB para a SVD conjunta nos dois caminhos).
- O piso é mais alto do que na versão anterior do script, que tinha cerca de
  −19 a −21 dB com 5267 coeficientes, μ = 0,1 e várias passadas. O motivo é a
  configuração atual: uma passada com μ = 0,4 gera mais desajuste
  [Artigos/Signal_Processing/Adaptive_Filtering.pdf, p. 92, Eq. (3.49)].

**Por faixa de frequência** (`figs/Real_Joint_freq_error.pdf`, médias em 5 Hz):

| Freq. | Piso S | Ind. S | Conj. S | Piso F | Ind. F | Conj. F |
|---|---|---|---|---|---|---|
| 5 Hz | −11,3 | −31,7 | −30,9 | −17,7 | −28,4 | −26,1 |
| 20 Hz | −20,9 | −27,2 | −27,1 | −18,4 | −24,9 | −24,8 |
| 32 Hz | +1,7 | −25,1 | −22,8 | +3,9 | −22,1 | −20,5 |
| 89 Hz | −5,7 | −23,6 | −22,4 | −4,8 | −19,8 | −19,2 |
| 93 Hz | −10,0 | −13,1 | −13,0 | −11,3 | −13,0 | −12,6 |
| 60 Hz | −27,0 | −28,4 | −28,2 | −20,6 | −24,6 | −24,4 |
| 120 Hz | −18,3 | −17,9 | −17,6 | −22,0 | −22,2 | −20,8 |
| 127,5 Hz | −25,5 | **−18,6** | **−18,2** | −14,6 | −14,6 | −14,5 |
| 160 Hz | −28,8 | −30,5 | −30,0 | −30,8 | **−26,2** | **−25,9** |
| 176 Hz | −31,1 | **−28,5** | **−21,3** | −28,2 | **−15,0** | **−13,5** |

(valores em dB)

- **O piso não é plano: ele sobe nas ressonâncias.**
  - Minha interpretação, não verificada: o "ruído" da saída inclui a resposta da
    viga a perturbações externas, que também é amplificada pelos modos. A
    incerteza do FIR cresce onde a saída tem mais ruído em relação à entrada.
  - Nas ressonâncias modeladas, o erro de compressão fica 8 a 27 dB abaixo do
    piso.
- **Entre as ressonâncias** (60, 120 Hz), o erro fica no nível do piso (dentro
  de cerca de 4 dB). Ali a compressão não é distinguível do ruído. Em 20 Hz, ele
  fica cerca de 6 dB abaixo.
- **Acima do piso:**
  1. **176 Hz:** ressonância fraca que não é modelada com r = 6. Em F, as duas SVDs
     ficam 13–16 dB acima do piso; em S, a conjunta fica cerca de 10 dB acima e a
     individual, cerca de 3 dB.
  2. **~127 Hz em S:** cerca de 7 dB acima do piso nas duas SVDs.
  3. **~160 Hz em F:** cerca de 5 dB acima do piso nas duas SVDs.

## 7. Testes complementares (não adotados)

Esses testes avaliam o ganho de modelar mais um modo. **A configuração
adotada continua r = 6.**

**4 modos (r = 8 nos dois métodos).**

| | Erro coef. S / F | NMSE S / F | Coeficientes |
|---|---|---|---|
| SVD individual, r = 8 | 0,033 / 0,034 | −11,71 / −12,10 dB | 2752 |
| SVD conjunta, r = 8 | 0,037 / 0,040 | −11,69 / −12,09 dB | 1512 |

- **Individual:** o 4º par reduz o erro dos coeficientes em 1,7 dB (S) e 1,2 dB (F).
- **Conjunta:** ganha menos (1,0 dB em S e 0,4 dB em F).
- **NMSE da saída:** quase não muda (≤ 0,02 dB), porque o 4º par é fraco
  (cerca de 5 % de σ1).

**SVD conjunta com mais ramos (r = 10).** A SVD conjunta com r = 10 chegou a:

- erro dos coeficientes de 0,034 / 0,039;
- NMSE de −11,70 / −12,09 dB, praticamente igual ao da individual com r = 8;
- 1926 coeficientes (−30 % em relação à individual com r = 8);
- 7270 operações (+32 %).

Ou seja, com ramos extras, a SVD conjunta chega à precisão da individual com
r = 8, ainda com menos coeficientes. Como o ganho na saída é desprezível, não há
motivo para aumentar o posto. A regra de posto proposta para isso (2 × número de
modos da união dos dois caminhos) **não foi aprovada**, e a metodologia mantém
r = 2 × modos.

## 8. Simulação em malha fechada

*Seções finais de `SVD_Compression/ActiveControl_Python/Main_ActiveControl_SVD.py`
(a partir de "CLOSED LOOP WITH THE DISSERTATION METHODOLOGY"). Dissertação:
`sec:malha-fechada`. Simulação, com uma única realização do ruído (semente fixa).*

Os ensaios anteriores avaliaram a compressão em malha aberta. Como o controle não
foi executado na bancada, o efeito da compressão no controle foi avaliado com a
viga simulada (3 modos, 832 Hz).

**Cenário.**
- Controlador por alimentação direta com FxNLMS (256 coeficientes,
  ψ = 10⁻³). A referência é a aceleração no sensor de referência menos a saída
  do modelo do caminho de *feedback*, x_c = x_r − ŷ_f [Batista2022, Eq. 4].
- Os caminhos foram identificados por NLMS (120 s de ruído branco, SNR de
  20 dB nos sensores). Com as respostas exatas, o FIR-SVD seria idêntico ao FIR,
  e o ensaio não teria interesse.
- Modelos: FIR identificado, FIR-SVD individual (B = 6), SVD conjunta (B = 6) e
  dois FIR truncados com o mesmo número de coeficientes por caminho dos filtros
  comprimidos (632 e 353 amostras, mesmo critério da `tab:real-baseline` da
  dissertação).
- A mesma realização do ruído é usada em todas as simulações, para que as
  diferenças venham só dos modelos.

### 8.1 Amortecimento de 0,01 (N = 2752)

| Modelo | Coef. (2 caminhos) | SER S / F (dB) |
|---|---|---|
| FIR identificado | 5504 | 26,6 / 22,5 |
| FIR-SVD individual | 1264 | 33,0 / 29,2 |
| SVD conjunta | 706 | 33,9 / 33,2 |
| FIR truncado (632) | 1264 | 17,0 / 15,6 |
| FIR truncado (353) | 706 | 13,9 / 13,0 |

Os filtros comprimidos ficam mais próximos da resposta verdadeira que o próprio
FIR identificado: o ruído de identificação vai em parte para os valores
singulares descartados.

- **Tons (0,98 × f_n, μ_c = 0,01):** atenuação total de 23,9 dB (FIR), 25,3 dB
  (FIR-SVD), 25,7 dB (conjunta) e 27,5 dB (truncados), limitada pelo ruído dos
  sensores. Com μ_c = 0,02, todos divergem.
- **Convergência (critério de energia, média móvel de 0,5 s):** FIR-SVD = FIR
  (diferença ≤ 0,1 s); conjunta até 2,5 s mais lenta. Os truncados convergem no
  mesmo tempo ou mais rápido e ficam estáveis até μ_c = 0,016. FIR, FIR-SVD e
  conjunta não convergem com μ_c ≥ 0,012.
- **Banda larga (5–300 Hz):** com o acelerômetro de referência, 2,4 dB com todos
  os modelos, limitado pela referência (perto do nó do 2º modo). Com a
  referência ideal, 9,7–9,8 dB com todos. Truncando os dois caminhos, a
  atenuação no 1º modo só cai com 100 coeficientes ou menos (22,3 → 16,6 dB com
  SER de 7 dB; 3,7 dB com 8 coeficientes).

### 8.2 Amortecimento de 0,001 (N = 27 785)

Na mesma viga, com ζ = 0,001 em todos os modos (a viga real tem 0,00085 a
0,00288), o FIR fica cerca de 10 vezes mais longo, e a truncagem com o mesmo
número de coeficientes fica muito mais severa.

| Modelo | Coef. (2 caminhos) | SER S / F (dB) |
|---|---|---|
| FIR identificado (450 s) | 55 570 | 25,7 / 21,1 |
| FIR-SVD individual | 4036 | 36,5 / 32,1 |
| SVD conjunta | 2092 | 37,0 / 36,1 |
| FIR truncado (2018) | 4036 | 10,9 / 11,2 |
| FIR truncado (1046) | 2092 | 7,3 / 9,5 |

Em torno do 1º modo, os truncados têm erro de fase de 37° a 67° e subestimam o
módulo na ressonância em 13,8 e 19,0 dB. Nos comprimidos, o erro é de no máximo
2,1° e 0,5 dB.

- **Passo:** com μ_c = 0,01, todos os modelos divergem, inclusive o FIR. Foram
  usados μ_c = 10⁻⁴ (300 s) e 0,002 (60 s).
- **Tons em f₁(1 + kζ), k de −8 a 8, μ_c = 10⁻⁴:** FIR-SVD e conjunta iguais ao
  FIR (≤ 0,1 dB), com atenuação de 16,7 a 35,0 dB. Os truncados têm a mesma
  atenuação em quase todas as frequências e convergem 2 a 5 vezes mais rápido.
  A exceção é o truncado de 2018 amostras em k = ±8, que não atenuou (−2,0 e
  −1,6 dB), sem explicação.
- **μ_c = 0,002 (perto do limite de estabilidade):** FIR, FIR-SVD e conjunta
  atenuam 21,4 dB na ressonância, mas amplificam 5 a 47 dB fora dela. O
  truncado de 1046 amostras atenua 7 a 34 dB em todas as frequências. Não
  explicado.
- **Banda larga, μ_c = 10⁻⁴, referência ideal:** atenuação no 1º modo de
  16,2 dB com FIR, FIR-SVD e conjunta, contra **6,5 dB (truncado 2018) e 4,2 dB
  (truncado 1046)**. Total de 10,1 a 10,5 dB com todos. Com o acelerômetro,
  3,3 a 3,8 dB com todos.

### 8.3 Interpretação

- A compressão não degradou o controle em nenhum cenário.
- Com tons, a truncagem também funciona. Isso é coerente com a análise do FxLMS:
  dentro do limite de adaptação lenta, o algoritmo converge com erro de fase de
  até quase 90° entre o caminho e o modelo, e o tempo de convergência cresce com
  a secante desse erro [Morgan1980, p. 457, Eq. 43; KuoMorgan1999, p. 946].
  Erros de cerca de 40° quase não afetam a convergência [KuoMorgan1999, p. 947,
  citando Boucher et al.].
- O erro de módulo só reescala o limite de estabilidade [KuoMorgan1999, p. 947].
  No FxNLMS, que normaliza pela potência da referência filtrada, um módulo
  subestimado na ressonância equivale a um passo maior nessa frequência
  (inferência). Isso é coerente com a convergência mais rápida dos truncados.
- A diferença a favor da compressão aparece na banda larga com amortecimento
  baixo: a perturbação ocupa toda a banda da ressonância, e a cauda da resposta
  passa a importar (interpretação).
- O N dado pelo tempo de acomodação é um critério de fidelidade em malha aberta.
  Para o FxNLMS com tons, um modelo mais curto basta. O comprimento mínimo do
  modelo para o controle não foi determinado.

## 9. Conclusões

1. A SVD conjunta funciona com os dados reais. Com r = 6, ela mantém a qualidade
   da SVD individual na saída prevista e usa quase metade dos coeficientes
   (92,3 % de compressão contra o FIR).
2. A estrutura de 2 valores singulares por modo, base da regra r = 2 × modos, se
   confirma nos dados reais (matriz de Hankel, Seção 4).
   Na matriz empilhada, há uma queda nítida após σ6 (cerca de 20 dB em S e
   11 dB em F).
3. Na prática, a *head* precisa de cerca de 8 amostras, e não de 2 como na
   simulação. Isso reduz o erro em 2 a 3,4 dB em relação a d = 2.
4. O erro das duas compressões fica abaixo do piso de ruído da identificação na
   energia total (folga de 9,8 a 10,3 dB). Nas ressonâncias modeladas, fica bem
   abaixo dele. As exceções são ressonâncias fora do modelo (176 Hz, e ~127 Hz
   em S e ~160 Hz em F).
5. O comprimento de 5 % de acomodação dado pela meia potência não é confiável
   neste ensaio, porque é limitado pela resolução da FFT no modo de 5 Hz. O
   comprimento foi definido pelos 5 % do segundo modo (32 Hz), N = 7275, com o
   modo de 5 Hz truncado.
6. Em malha fechada (simulação, Seção 8), FIR-SVD e SVD conjunta tiveram a mesma
   atenuação e a mesma convergência que o FIR. Com tons, FIR truncados com o
   mesmo número de coeficientes também funcionaram, mas, com ζ = 0,001 e banda
   larga, só os comprimidos mantiveram a atenuação do 1º modo (16,2 contra 4,2 a
   6,5 dB).

## 10. Limitações e pontos a verificar

- **Segundo par em 88,7 Hz:** o 4º par de Hankel tem a mesma frequência do
  terceiro modo. Falta verificar a origem (amortecimento variável ou dois modos
  próximos).
- **Ressonância de 176 Hz:** não é modelada com r = 6, e o erro ali fica acima do
  piso. O mesmo ocorre, com menor diferença, em ~127 Hz (S) e ~160 Hz (F).
- **Piso de ruído:** a explicação para o piso subir nas ressonâncias (perturbações
  externas amplificadas pelos modos) não foi verificada. Uma gravação com o
  atuador desligado permitiria checá-la.
- **Modo de 5 Hz:** ele não se acomoda dentro dos 7275 coeficientes. Esse é um erro
  de truncamento do próprio FIR, comum às três implementações.
- **Malha fechada:** só em simulação, com uma realização do ruído e uma
  configuração de sensores. Com μ_c = 0,002 e ζ = 0,001, a amplificação dos
  modelos completos fora da ressonância e a falha do truncado de 2018 amostras
  em k = ±8 não foram explicadas. O controle com os filtros comprimidos na
  bancada real não foi feito.

## Referências

- Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf
  (`\cite{Jalmby2024}`): PDF p. 4, Eq. (9); p. 851 (PDF p. 2), Sec. II; p. 852, Sec. II; p. 854, Fig. 3.
- Artigos/Signal_Processing/Adaptive_Filtering.pdf (`\cite{Diniz2013}`): p. 92, Eq. (3.49); p. 603, Eq. (15.52).
- Artigos/Signal_Processing/SSA_for_time_series.pdf (`\cite{Golyandina2013}`): p. 12–13, Sec. 2.1.1, Eq. (2.4).
- Artigos/Active_Control/batista2022.pdf (`\cite{Batista2022}`): p. 2324, Sec. II-A, Eqs. (4) e (9).
- Artigos/Active_Control/morgan1980.pdf (`\cite{Morgan1980}`): p. 457, Sec. IV-A, Eq. (43).
- Artigos/Active_Control/Active_Noise_Control_Tutorial_Review.pdf (`\cite{KuoMorgan1999}`): p. 946, Sec. II-C(1); p. 947, Sec. II-C(2).
