# Christmas Photobooth FISC

## Descripcion

Photobooth interactivo con tematica navidena, desarrollado
para actividades recreativas de la FISC por los Operadores.

Utiliza vision artificial para detectar rostros y reconocer
gestos, permitiendo capturar fotografias sin contacto fisico.

## Funcionalidades

- Reconocimiento de gestos mediante MediaPipe.
- Accesorios faciales navidenos.
- Filtros fotograficos y marcos decorativos.
- Registro de participantes mediante QR.
- Captura de hasta tres fotografias por sesion.
- Generacion automatica de photostrips.
- Envio de fotografias mediante correo electronico.
- Efectos de sonido y animaciones.
- Suspension automatica de la camara.
- Control de inactividad.
- Panel administrativo con estadisticas persistentes.
- Mural navideno animado.
- Moderacion de fotografias.
- Exportacion de estadisticas y copias de seguridad.

## Tecnologias

- Python 3.12
- Flask
- OpenCV
- MediaPipe
- NumPy
- Pillow
- HTML, CSS y JavaScript
- SMTP y QRCode

## Instalacion en Windows

Clonar el repositorio y acceder a su carpeta.

Crear el entorno virtual:

```powershell
py -3.12 -m venv .venv
```

Instalar las dependencias:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Crear el archivo de configuracion:

```powershell
Copy-Item .env.example .env
notepad .env
```

Configurar la direccion IP del equipo y las credenciales
de correo electronico.

## Ejecucion

```powershell
.\.venv\Scripts\python.exe app.py
```

## Interfaces

| Interfaz | URL |
| --- | --- |
| Photobooth | http://127.0.0.1:5000/ |
| Administracion | http://127.0.0.1:5000/admin |
| Mural navideno | http://127.0.0.1:5000/mural |

## Gestos

| Gesto | Accion |
| --- | --- |
| Victory | Capturar fotografia |
| Thumb Up | Aceptar fotografia |
| Thumb Down | Rechazar fotografia |
| Pointing Up | Cambiar marco |
| Closed Fist | Cambiar accesorios |
| OK | Cambiar filtro fotografico |
| Open Palm | Cancelar sesion |
| ILoveYou | Finalizar sesion |

## Privacidad

Las fotografias, estadisticas y credenciales se almacenan
localmente y no forman parte del repositorio.

La publicacion de photostrips en el mural requiere
autorizacion del participante.

## Version

v1.0.0 - Version estable inicial.

## Creditos

Christmas Photobooth FISC 2026.
Por los Operadores.
