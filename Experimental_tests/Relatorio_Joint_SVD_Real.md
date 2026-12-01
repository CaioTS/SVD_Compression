# Relatório: SVD conjunta dos caminhos secundário e de *feedback* com dados reais

*Documento de trabalho, ainda fora da dissertação. Script: `Joint_SVD_Real.py`; descrição do código: `Joint_SVD_Real.md`; figuras em `figs/`.*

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
| NMSE S / F (dB) | −9,09 / −9,34 | **−9,32 / −9,65** | −9,18 / −9,52 | −8,91 / −9,24 |

- **μ pequeno:** o filtro não converge numa passada.
- **μ grande:** o desajuste cresce, pois o excesso de MSE é proporcional a μ
  [Artigos/Signal_Processing/Adaptive_Filtering.pdf, p. 92, Eq. (3.49)].
- **Escolha:** μ = 0,4, que fica no meio-termo.

## 3. Metodologia aplicada (`methodology.py`)

**Modos e posto.** Foram encontradas 3 ressonâncias, em 4,94, 31,93 e 88,7 Hz, as
mesmas nos dois caminhos. Pela regra da metodologia, o posto é r = 2 × 3 = **6**,
porque cada modo é um par de polos complexos conjugados.

**Comprimento (5 % de acomodação).** O modo de 5 Hz define o comprimento. Sua
banda de −3 dB tem cerca de um *bin* da FFT de largura, então o amortecimento pelo
método de meia potência depende do próprio tamanho do FIR:

| Tamanho do FIR | ζ em 5 Hz (meia potência) | Comprimento de 5 % |
|---|---|---|
| 2500 | 0,0099 | ~4500 |
| 6000 | 0,0055 | ~7300 |
| 8000 | 0,0029 | 14044 |

Pela envoltória da resposta ao impulso, ζ ≈ 0,0023 em 5 Hz, o que exigiria cerca
de 41 s (~17000 coeficientes). Por isso o FIR foi **fixado em 8000 coeficientes**.
Ao final dele, o modo de 5 Hz ainda não se acomodou totalmente.

## 4. Head e tail

**Comprimento da *head*.** As primeiras amostras da resposta não seguem a soma de
exponenciais dos modos. Elas incluem o atraso de transporte (h[0] ≈ 0 em S; h[0]
e h[1] pequenos em F) e componentes rápidas. Essas amostras ficam num FIR direto,
a *head*, e a SVD é aplicada só à *tail*.

Na simulação, d = 2 era exato. Nos dados reais:

- testando d = 0 a 20, o erro com r = 6 cai até d ≈ 5–6 e depois fica estável;
- foi adotado **n_delay = 6 amostras** (14,4 ms), igual para os dois caminhos,
  já que U e V são compartilhados;
- o ganho em relação a d = 2 é pequeno: 0,6 dB em S e 0,3 dB em F.

Figura: `figs/Real_head_length.pdf`.

**Dois valores singulares por modo.** Uma soma de m senoides amortecidas,
reorganizada em matriz, "will have rank 2m_s"
[Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf, p. 851, Sec. II].

Na matriz empilhada R × C, os dois valores singulares de um modo não saem iguais.
Na matriz de Hankel da *tail* (1000 × 6993), cada modo aparece como um par quase
igual. A FFT da componente reconstruída de cada par (média nas antidiagonais,
[Artigos/Signal_Processing/SSA_for_time_series.pdf, p. 12–13, Sec. 2.1.1, Eq. (2.4)])
mostra qual ressonância o par carrega:

| Par | S (σ/σ1) | F (σ/σ1) | Frequência |
|---|---|---|---|
| σ1, σ2 | 1,000; 0,998 | 1,000; 0,998 | 31,9 Hz |
| σ3, σ4 | 0,489; 0,488 | 0,455; 0,454 | 88,6 Hz |
| σ5, σ6 | 0,370; 0,366 | 0,105; 0,104 | 4,95 Hz |
| σ7, σ8 (fora do modelo) | 0,095; 0,095 | 0,088; 0,088 | 93,9 Hz (S) / 92,2 Hz (F) |

- **Os 3 modos do modelo** aparecem como pares nítidos nos dois caminhos.
- **O modo de 5 Hz é fraco no *feedback*:** em F, seu par (0,105) fica pouco
  acima do 4º par (0,088).
- **4ª ressonância:** há uma ressonância fraca perto de 92–94 Hz, mas em
  frequências diferentes em S e F (diferença de 1,7 Hz). Nos outros três modos, a
  diferença é de até 0,01 Hz. Isso indica que não é o mesmo polo nos dois caminhos
  (a verificar).

Figura: `figs/Real_Hankel_pairs.pdf`.

## 5. Resultados: SVD individual × SVD conjunta (r = 6)

A matriz da *tail* tem 108 × 74 amostras. Com a *head* de 6 amostras, o filtro
completo tem 7998 coeficientes.

**Precisão:**

| | Erro relativo dos coef. S / F | NMSE da saída S / F |
|---|---|---|
| FIR completo | 0 / 0 | −9,32 / −9,64 dB |
| SVD individual | 0,123 / 0,118 | −9,21 / −9,43 dB |
| SVD conjunta | 0,127 / 0,138 | −9,21 / −9,42 dB |

**Recursos (os dois caminhos juntos, métrica da metodologia):**

| | Memória | Coeficientes | Operações | Compressão mem. / coef. / op. |
|---|---|---|---|---|
| FIR | 31992 | 15996 | 31990 | — |
| SVD individual | 19636 | 2196 | 4402 | 38,6 / 86,3 / 86,2 % |
| SVD conjunta | 18616 | **1176** | 4534 | 41,8 / **92,6** / 85,8 % |

Principais pontos:

1. **A SVD conjunta funciona com os dados reais.** O NMSE da saída é praticamente
   igual ao da SVD individual (diferença ≤ 0,01 dB) e fica cerca de 0,1–0,2 dB
   abaixo do FIR completo.
2. **A conjunta usa quase metade dos coeficientes da individual** (1176 contra
   2196). Em relação aos dois FIRs, isso é uma compressão de 92,6 %. As operações
   aumentam pouco (+3 %), por causa dos núcleos 6 × 6.
3. **O erro dos coeficientes do *feedback* é maior na conjunta** (0,138 contra
   0,118). Isso não aparece no NMSE da saída, mas mostra que as bases comuns
   favorecem o caminho secundário em F.
4. **Ângulos principais entre os subespaços de posto 6 de S e F:**
   - U: 87°, 82°, 10°, 3°, 2°, 2°;
   - V: 89°, 83°, 11°, 2°, 1°, 1°.

   Cerca de 4 direções são comuns e 2 não são. Minha interpretação, não
   verificada: em F, o par de 5 Hz está no mesmo nível do par de 92 Hz, e a 6ª
   direção de F mistura os dois.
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
- Com isso, a energia de ruído do FIR de 7998 coeficientes é estimada como
  7998 × média(coef. não causais²).
- Com 250 coeficientes, o próprio piso tem incerteza de cerca de ±0,4 dB.

**Energia total (relativa a ‖h‖²):**

| | SVD individual | SVD conjunta | Piso de ruído |
|---|---|---|---|
| Secundário | −18,2 dB | −17,9 dB | **−13,9 dB** |
| *Feedback* | −18,6 dB | −17,2 dB | **−15,5 dB** |

- Nos dois caminhos, o erro das duas compressões fica **abaixo do piso de ruído**.
  A folga da SVD conjunta é de 4,0 dB em S e 1,7 dB em F.
- O piso é bem mais alto do que na versão anterior do script, que tinha cerca de
  −19 a −21 dB com 5267 coeficientes, μ = 0,1 e várias passadas. O motivo é a
  configuração atual: uma passada com μ = 0,4 gera mais desajuste
  [Artigos/Signal_Processing/Adaptive_Filtering.pdf, p. 92, Eq. (3.49)].

**Por faixa de frequência** (`figs/Real_Joint_freq_error.pdf`, médias em 5 Hz):

| Freq. | Piso S | Ind. S | Conj. S | Piso F | Ind. F | Conj. F |
|---|---|---|---|---|---|---|
| 5 Hz | −8,7 | −19,9 | −18,8 | −14,5 | **−3,9** | −16,7 |
| 32 Hz | +2,2 | −18,3 | −18,4 | +4,2 | −16,6 | −16,8 |
| 89 Hz | −4,7 | −12,7 | −14,9 | −2,3 | −15,4 | −11,9 |
| 60 Hz | −13,8 | −15,0 | −14,9 | −18,0 | −17,7 | −17,6 |
| 120 Hz | −13,2 | −13,0 | −12,8 | −16,3 | −16,2 | −15,8 |
| 176 Hz | −23,1 | −22,7 | **−18,0** | −16,7 | **−12,9** | **−11,4** |

(valores em dB)

- **O piso não é plano: ele sobe nas ressonâncias.**
  - Minha interpretação, não verificada: o "ruído" da saída inclui a resposta da
    viga a perturbações externas, que também é amplificada pelos modos. A
    incerteza do FIR cresce onde a saída tem mais ruído em relação à entrada.
  - Nas ressonâncias modeladas, o erro de compressão fica 10 a 20 dB abaixo do
    piso.
- **Entre as ressonâncias** (20, 60, 120 Hz), o erro fica no nível do piso
  (±2 dB). Ali a compressão não é distinguível do ruído.
- **Acima do piso, em dois pontos:**
  1. **176 Hz:** ressonância fraca que não é modelada com r = 6. Em F, as duas SVDs
     ficam 4–5 dB acima do piso; em S, só a conjunta (5 dB).
  2. **5 Hz no *feedback*, SVD individual:** −3,9 dB contra um piso de −14,5 dB.
     - Como o modo de 5 Hz é fraco em F, a SVD individual de F com r = 6 o
       representa só em parte. Ela usa parte das 6 direções para a ressonância de
       ~92 Hz, o que é coerente com os ângulos principais da Seção 5.
     - A SVD conjunta não tem esse problema (−16,7 dB), porque as bases comuns
       recebem o modo de 5 Hz do caminho secundário, onde ele é forte.

## 7. Testes complementares (não adotados)

Esses testes foram feitos para entender a 4ª ressonância. **A configuração
adotada continua r = 6.**

**4 modos (r = 8 nos dois métodos).**

| | Erro coef. S / F | NMSE S / F | Coeficientes |
|---|---|---|---|
| SVD individual, r = 8 | 0,102 / 0,105 | −9,22 / −9,51 dB | 2888 |
| SVD conjunta, r = 8 | 0,122 / 0,120 | −9,21 / −9,48 dB | 1584 |

- **Individual:** o 4º modo reduz o erro dos coeficientes em cerca de 1,5 dB.
- **Conjunta:** ganha pouco, porque a 4ª ressonância está em frequências diferentes
  em S e F, e as bases comuns não conseguem acomodar as duas com só 2 ramos extras.
- **NMSE da saída:** quase não muda (≤ 0,08 dB), porque o modo é fraco.

**SVD conjunta com mais ramos (r = 10).** Contando 3 modos comuns mais 1 próprio de
cada caminho, a SVD conjunta com r = 10 chegou a:

- erro dos coeficientes de 0,106 / 0,108;
- NMSE de −9,21 / −9,50 dB, praticamente igual ao da individual com r = 8;
- 2018 coeficientes (−30 % em relação à individual com r = 8);
- 7614 operações (+31 %).

Ou seja, a SVD conjunta consegue se adaptar a polos não compartilhados, desde que
receba ramos extras para eles. A regra de posto proposta para isso (2 × número de
modos da união dos dois caminhos) **não foi aprovada**, e a metodologia mantém
r = 2 × modos.

## 8. Conclusões

1. A SVD conjunta funciona com os dados reais. Com r = 6, ela mantém a qualidade
   da SVD individual na saída prevista e usa quase metade dos coeficientes
   (92,6 % de compressão contra o FIR).
2. A estrutura de 2 valores singulares por modo, base da regra r = 2 × modos, se
   confirma nos dados reais (matriz de Hankel, Seção 4).
3. Na prática, a *head* precisa de cerca de 6 amostras, e não de 2 como na
   simulação. O efeito no erro, porém, é pequeno.
4. O erro das duas compressões fica abaixo do piso de ruído da identificação na
   energia total (folga de 1,7 a 4,3 dB). Nas ressonâncias modeladas, fica bem
   abaixo dele. Em 5 Hz no *feedback*, a SVD conjunta representa o modo melhor
   que a individual.
5. O comprimento de 5 % de acomodação dado pela meia potência não é confiável
   neste ensaio, porque é limitado pela resolução da FFT no modo de 5 Hz. O FIR
   ficou fixo em 8000 coeficientes, com o modo de 5 Hz truncado.

## 9. Limitações e pontos a verificar

- **Ressonância perto de 92–94 Hz:** ela aparece em frequências diferentes em S
  e F. Falta verificar a origem física, por exemplo um modo de torção ou dois
  modos próximos.
- **Ressonância de 176 Hz:** não é modelada com r = 6, e o erro ali fica acima do
  piso.
- **Piso de ruído:** a explicação para o piso subir nas ressonâncias (perturbações
  externas amplificadas pelos modos) não foi verificada. Uma gravação com o
  atuador desligado permitiria checá-la.
- **Modo de 5 Hz:** ele não se acomoda dentro dos 8000 coeficientes. Esse é um erro
  de truncamento do próprio FIR, comum às três implementações.

## Referências

- Artigos/Signal_Processing/Multi-Channel_Low-Rank_Convolution_of_Jointly_Compressed_Room_Impulse_Responses.pdf
  (`\cite{Jalmby2024}`): PDF p. 4, Eq. (9); p. 851 (PDF p. 2), Sec. II.
- Artigos/Signal_Processing/Adaptive_Filtering.pdf (`\cite{Diniz2013}`): p. 92, Eq. (3.49); p. 603, Eq. (15.52).
- Artigos/Signal_Processing/SSA_for_time_series.pdf (`\cite{Golyandina2013}`): p. 12–13, Sec. 2.1.1, Eq. (2.4).
