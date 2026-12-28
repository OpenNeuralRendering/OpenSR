# OpenSR

[English](README.md) | Português (Brasil) | [简体中文](README.zh-CN.md)

> **Este projeto acabou.** A última versão é a 0.1.6, lançada em dezembro de 2026. Ela continua funcionando e pode ser baixada,
> mas ninguém a mantém: não haverá correções nem suporte a drivers ou jogos novos, e issues e pull requests podem ficar
> sem resposta.
>
> O código é software livre sob a GPL-3.0-or-later. Forks são bem-vindos: mantenha a licença e os créditos, e use um nome
> seu. Comece pelo [BUILDING.md](BUILDING.md). Veja também os [problemas conhecidos](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/KNOWN-ISSUES.md)
> e os [drivers futuros](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md) (em inglês).

O OpenSR roda as redes do DLSS Super Resolution da NVIDIA (presets K, L e M) em placas AMD Radeon RX 9000 (RDNA4), com
kernels escritos do zero. É o runtime de Super Resolution do projeto OpenNR: quando um jogo pede DLSS Super
Resolution, o OptiScaler entrega o quadro ao OpenSR. Placas RX 7000 e gráficos integrados RDNA3 / RDNA 3.5 são
experimentais, assim como as placas RX 6000 com o preset K e o Linux pelo Proton.

**Estado:** 0.1.6, a última versão, dezembro de 2026.

Copyright (c) 2026 OpenNR. Licença: GPL-3.0-or-later (veja [Licença](#licença)).

Discord: <https://discord.gg/2Tvt9KNWTt> · Ko-fi: <https://ko-fi.com/T6T213OVFE>

## Requisitos

- **Placa**: uma RX 9000 (RDNA4). Placas RX 7000 e gráficos RDNA3 / RDNA 3.5 são experimentais, com um conjunto de
  kernels próprio (`opensr-gfx11\`); deram imagem correta em quatro máquinas (duas RX 7900 XTX, uma RX 7800 XT e uma
  Radeon 8060S). As RX 6000 (RDNA2) são experimentais e só com o preset K, também com um conjunto de kernels próprio
  (`opensr-gfx103\`); uma RX 6800 deu imagem correta no kit de teste, e nenhuma RX 6000 rodou num jogo ainda. Gráficos
  integrados RDNA2 e placas mais antigas não são suportados.
- **Driver**: um driver AMD Adrenalin atual (feito e testado com o 26.11.2 e o 26.12.1). Para drivers mais
  novos que esta versão, veja o [FUTURE-DRIVERS.md](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md) (em inglês). No Linux, o RADV do Mesa: veja
  [OpenNR no Linux](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/docs/LINUX.pt-BR.md).
- **Jogo**: um jogo D3D12 ou Vulkan com DLSS Super Resolution (Vulkan só pelo OptiScaler do OpenNR, experimental).
- **Arquivo da NVIDIA**: `nvngx_dlss.dll` 310.5.3 ou mais novo, para K, L e M (310.2.1 e 310.3.0 só têm o K; 310.1 e
  2.x são recusados). O OpenSR lê os pesos da rede desse arquivo, no PC do jogador, quando o jogo abre. A maioria dos
  jogos recentes já traz esse arquivo. Este projeto não distribui nenhum arquivo da NVIDIA. Existem várias compilações
  da mesma versão; o OpenSR confere os pesos pelo conteúdo, então qualquer uma serve.

## Instalação e uso

### No OptiScaler OpenNR

O OpenSR vem embutido no [fork OpenNR do OptiScaler](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler). Coloque o
`OpenSrRuntime.dll` e a pasta `opensr\` ao lado do OptiScaler (a RX 7000 também precisa de `opensr-gfx11\`, e a RX 6000 de
`opensr-gfx103\`) e, no
`OptiScaler.ini`:

```
[OpenSR]
Enabled=true
Preset=K
```

O OpenSR também aparece na lista de upscalers do menu do Insert, com um cartão próprio para as opções. Ele procura o
`nvngx_dlss.dll` primeiro em `opensr\` e depois no jogo. Se não puder rodar (placa, DLL, resolução de render maior que
a de saída, erro), o jogo recebe o FSR pelo resto da sessão.

### Como plugin do OptiScaler oficial

São dois plugins. Use o da sua versão do OptiScaler.

**OptiScaler 0.10 (as versões nightly com a API de plugins): `opensr-amd.asi`**, escrito pelo TheAutomatic. Ele traz o
runtime dentro e acrescenta uma aba OpenSR em PLUGINS no menu do OptiScaler.

1. Copie `OptiScaler\plugins\opensr-amd.asi` e a pasta `opensr-amd\` para o lado do OptiScaler, mantendo as pastas.
2. No `OptiScaler.ini`: `[Plugins] LoadAsiPlugins=true` e `[Upscalers] Dx12Upscaler=OpenSR`.

**OptiScaler 0.9.5 e anteriores: `OpenSR.asi`**, o plugin das versões passadas. O resto desta seção é sobre ele.

O `OpenSR.asi` funciona com o OptiScaler oficial (testado com o 0.9.5). No nosso fork o plugin se desliga sozinho,
porque o OpenSR já vem embutido.

1. Copie `plugins\OpenSR.asi` para a pasta `plugins\` do OptiScaler.
2. Copie `opensr\` (e `opensr-gfx11\` para RX 7000) e o `OpenSR.ini` para o lado do OptiScaler.
3. No `OptiScaler.ini`: `[Plugins] LoadAsiPlugins=true`. Se o jogo abre com outra pasta de trabalho, ponha o caminho
   completo em `[Plugins] Path`.
4. Ligue o DLSS no jogo. Aparece o aviso "OpenSR / on: preset ..." no canto superior direito.

No jogo, a barra lateral do OpenSR abre e fecha com a tecla do menu do OptiScaler (**Insert**), ao lado do menu dele, ou
sozinha com **Ctrl+F10**; **Esc** fecha. Ela tem o botão de ligar / desligar, as opções abaixo e uma tabela de estado, em
inglês, português ou chinês (o idioma do Windows por padrão). **Ctrl+F11** liga e desliga o OpenSR. As teclas podem ser
trocadas no `OpenSR.ini` (`[Overlay] MenuKey`, `[Overlay] PanelKey`, `[OpenSR] ToggleKey`).

### Opções

| Opção | Valores | O que faz |
|---|---|---|
| `Preset` | `K`, `L`, `M` (no plugin também `auto`) | K é o mais leve; L e M são mais novos e mais pesados. `auto` usa o preset que o jogo pede quando é K, L ou M; senão, K |
| `Fast` | `true` (padrão), `false` | L e M: contas mais simples dentro da rede, mais rápido com a mesma aparência |
| `HistoryFilter` | `false` (padrão), `true` | L e M: o filtro dos quadros anteriores igual ao da NVIDIA (mais lento) |

## Desempenho e qualidade

Tempo de GPU por quadro, RX 9070 XT, fora de jogo:

| | 1080p Quality | 1440p Quality | 1080p DLAA |
|---|---|---|---|
| K | 0,70 ms | 1,19 ms | 0,72 ms |
| L | 1,86 ms | 2,15 ms | 3,73 ms |
| M | 1,28 ms | 1,54 ms | 2,48 ms |

No Cyberpunk 2077 em 1080p Quality, na mesma placa (ray tracing desligado), o painel mostrou K 0,76 ms, L 1,75 ms, M 1,25 ms.

A 0.1.3 na mesma placa, 1080p Quality, fora de jogo: K 0,71 ms, L 1,73 ms, M 1,17 ms. O L e o M guardam o histórico
em texturas nela por padrão (veja [Como funciona](#como-funciona)).

RX 7000 e RDNA 3.5, fora de jogo (kit de teste 2.0 rodado por jogadores, L e M com o perfil rápido):

| | M 1080p Quality | M 1440p Quality | M 1080p DLAA | L 1080p Quality | L 1440p Quality | L 1080p DLAA |
|---|---|---|---|---|---|---|
| RX 7900 XTX (driver 32.0.32015.16001) | 2,34 ms | 4,13 ms | 4,68 ms | 3,46 ms | 6,23 ms | 7,22 ms |
| RX 7900 XTX (driver 32.0.32015.7029) | 2,43 ms | 4,30 ms | 4,81 ms | 3,60 ms | 6,37 ms | 7,42 ms |
| RX 7800 XT (driver 32.0.32015.7029) | 4,19 ms | 7,11 ms | 8,31 ms | 6,26 ms | 10,82 ms | 12,89 ms |
| Radeon 8060S (driver 32.0.31032.1003) | 8,59 ms | 16,75 ms | 18,48 ms | 14,19 ms | 25,30 ms | 29,91 ms |

São 2 a 9% menos que o build anterior da RX 7000, medidos na mesma rodada em cada máquina. O K em 1080p Quality, de um
kit anterior: RX 7900 XTX 0,77-0,82 ms, RX 7800 XT 1,26-1,31 ms, Radeon 8060S 2,36 ms.

Na RX 7000 os tempos do L e do M são o limite da placa (sem FP8, instruções de matriz mais lentas).

RX 6000, fora de jogo (RX 6800 com os ajustes de fábrica, kit de teste 10 rodado por um jogador): K em 1080p Quality
3,80 ms, em 1440p Quality 6,56 ms.

Qualidade contra a saída da própria NVIDIA (capturada numa placa RTX série 50), PSNR médio numa sequência com
histórico, opções padrão:

| | Quality | Balanced | Performance | DLAA |
|---|---|---|---|---|
| K | 68,39 dB | 68,23 dB | 67,42 dB | 68,84 dB |
| L | 51,70 dB | 51,11 dB | 50,01 dB | 53,19 dB |
| M | 50,36 dB | 49,41 dB | 48,15 dB | 52,02 dB |

## Como funciona

- O runtime lê os pesos da rede do `nvngx_dlss.dll` do jogador quando abre. Ele os acha pelas seções do arquivo e,
  quando a disposição é outra, pelo conteúdo de cada tensor (SHA-256).
- Os kernels são shaders de computação GLSL nossos, compilados para SPIR-V. Rodam no próprio dispositivo D3D12 do jogo
  e são gravados na command list do jogo. Num jogo Vulkan rodam no próprio dispositivo Vulkan do jogo (o OptiScaler
  acrescenta o que eles precisam quando o jogo o cria) e são gravados no command buffer do jogo; ali as entradas e a
  saída são lidas e escritas no lugar quando as imagens do jogo permitem, e copiadas quando não.
- Os kernels leem direto as texturas de cor, profundidade e movimento do jogo quando o formato permite (cor RGBA16F ou
  R11G11B10F; profundidade R32F, D32F, D32S8 ou R16F; movimento RG16F, RG32F ou RGBA16F). Os outros formatos (cor de 8 e
  10 bits, profundidade D24 ou de 16 bits, UNORM e SNORM de 16 bits, RGB32F, RGB10A2 de faixa estendida, cor de 5 e 4
  bits) passam antes por uma cópia de conversão. Com o movimento em RGBA16F (Cyberpunk
  2077 com ray tracing), ler direto economiza de 0,04 a 0,08 ms por quadro em 1080p Quality numa RX 9070 XT.
- Na RX 9000, em jogos D3D12, o L e o M guardam o histórico em texturas lidas pelo amostrador da placa: 4 a 10% menos
  tempo de GPU, mesma qualidade. `[OpenSR] HistoryTexture=false` (ou `OSR_RRL_TEX=0`) o deixa em buffers, para diagnóstico.
- Na RX 9000, L e M usam instruções de matriz em FP8. Alguns kernels podem usar código de máquina gerado antes pelo
  compilador ACO do Mesa (lista em `opensr\aco\aco.txt`); sem ele, vale o compilador do driver.

### Sala limpa

- Os kernels, o carregador de pesos e o runtime são trabalho nosso. Nenhum port GPL do DLSS foi aberto ou usado, e
  nenhum código do OptiScaler foi copiado para cá.
- O que as redes fazem foi descoberto a partir da DLL da NVIDIA e de capturas do runtime da NVIDIA em hardware da
  NVIDIA, e a saída é conferida contra essas capturas.
- Nenhum binário, peso ou kernel extraído da NVIDIA está neste repositório ou nos pacotes dele.

## Como compilar

O [BUILDING.md](BUILDING.md) tem todas as opções, os outros conjuntos de kernels e os testes. O [DEVELOPMENT.md](DEVELOPMENT.md) explica o
código, para quem quiser continuar o projeto. Os dois estão em inglês.

Precisa do Visual Studio 2026 (MSVC), CMake 3.24 ou mais novo, Python 3 e o Vulkan SDK (pelo `glslangValidator`, pelo `dxc` e
pelo `spirv-opt`).

```
cmake -S runtime -B out/rt/build -G "Visual Studio 18 2026" -A x64
cmake --build out/rt/build --config Release
```

Depois disso, `out\rt\build\stage\` tem o `OpenSrRuntime.dll`, a pasta `opensr\` e o `plugins\OpenSR.asi`. A interface
C está em `runtime\include\opensr_api.h`. Os kernels da RX 7000 saem de um segundo build com `-DOSR_GFX11=ON`, que
grava `stage\opensr-gfx11\`, e os da RX 6000 de um terceiro com `-DOSR_RDNA2=ON`, que grava `stage\opensr-gfx103\`.

## Limites conhecidos

- Só D3D12 e Vulkan. Jogos D3D11 não são suportados. Nos jogos Vulkan o dispositivo é preparado quando o jogo o cria:
  o OpenSR só aparece num jogo Vulkan aberto com o OptiScaler já instalado, e `[OpenSR] Enabled=true` é necessário em
  jogos cuja instância Vulkan é mais antiga que 1.3. O Vulkan é experimental, e o Red Dead Redemption 2 é o
  único jogo testado. Até a 0.1.5 ele levava ali várias vezes o tempo do D3D12, porque o driver da AMD compila de outro
  jeito para alguns jogos, pelo nome; as versões mais novas compilam os kernels à parte disso. O OpenNR Installer só oferece o OpenSR em jogos D3D12.
- O OpenSR não é usado quando a resolução de render é maior que a de saída.
- RX 6000: só o preset K; o L e o M são lentos demais nela.
- Linux: só a RX 9070 XT foi testada.
- Com o plugin no OptiScaler oficial, o OptiScaler não vê o upscaling enquanto o OpenSR roda: a escala de saída, a
  nitidez RCAS, a troca de upscaler pelo menu e a geração de quadros alimentada pelo upscaler não valem, e o menu do
  OptiScaler mostra "Please select DLSS or XeSS...". Use a barra lateral do OpenSR.
- Não testado: o plugin com o OptiScaler 10, o plugin numa RX 7000 dentro de um jogo, a maioria dos jogos além do
  Cyberpunk 2077.

## Projetos relacionados

- [OpenRR](https://github.com/OpenNeuralRendering/OpenRR): DLSS Ray Reconstruction em AMD.
- [OpenFG](https://github.com/OpenNeuralRendering/OpenFG): DLSS Frame Generation em AMD.
- [Fork OpenNR do OptiScaler](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler) e o
  [OpenNR Installer](https://github.com/zmodelerlover/OpenNR-Installer/releases).

## Créditos

- mochizuki0323 ([DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)): o carregador ACO em que o
  `runtime\src\aco_pal.hpp` se baseia.
- TheAutomatic (OpenRR-ASI): a barra lateral do plugin é adaptada do menu
  dele, e o histórico em texturas do L e do M vem do trabalho dele no OpenSR.
- Emion: os testes dos kernels da RX 6000 numa RX 6900 XT de verdade.
- j0nsh1n ([rdna4-study](https://github.com/j0nsh1n/rdna4-study)): a pesquisa sobre RDNA 4 e FP8 por trás de vários
  kernels da RX 9000.
- Os jogadores que rodaram os kits de teste da RX 7000, da RX 6000 e do Linux.

## Licença

Copyright (c) 2026 OpenNR.

O OpenSR é software livre sob a GNU General Public License, versão 3 ou (a seu critério) qualquer versão posterior
(GPL-3.0-or-later). O texto completo está em [`LICENSE`](LICENSE). As partes de terceiros seguem as próprias licenças,
listadas em [`THIRD_PARTY.md`](THIRD_PARTY.md).

mochizuki0323, TheAutomatic e PotterSkxawng também podem usar este código sob a licença MIT: veja [`MIT-PERMISSION.md`](MIT-PERMISSION.md).

Os builds de teste distribuídos antes desta mudança saíram sob a licença MIT e continuam sob ela.

NVIDIA, DLSS e os modelos do DLSS são da NVIDIA. Este projeto não tem ligação com a NVIDIA nem com a AMD.
