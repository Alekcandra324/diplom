"""
СКРИПТ ДЛЯ СКАЧИВАНИЯ HDR ИЗОБРАЖЕНИЙ (RIT HDR Photographic Survey)
Сохраняет изображения в папку ./hdr_images
"""

import os
import requests
from urllib.parse import urljoin

# Официальный список файлов из RIT HDR survey (прямая ссылка на архив)
BASE_URL = "https://www.cis.rit.edu/fairchild/HDRPS/"
# Список имён файлов (частичный, для примера; можно расширить до 100+ имён)
FILE_NAMES = [
    "AirBellows.hdr", "AirBellows2.hdr", "AirBellows3.hdr",
    "BackYard.hdr", "BackYard2.hdr", "BackYard3.hdr",
    "BandWagon.hdr", "BandWagon2.hdr", "BandWagon3.hdr",
    "BarBQue.hdr", "BarBQue2.hdr", "BarBQue3.hdr",
    "BigTree.hdr", "BigTree2.hdr", "BigTree3.hdr",
    "Billards.hdr", "Billards2.hdr", "Billards3.hdr",
    "BlowUp.hdr", "BlowUp2.hdr", "BlowUp3.hdr",
    "Booth.hdr", "Booth2.hdr", "Booth3.hdr",
    "Bunker.hdr", "Bunker2.hdr", "Bunker3.hdr",
    "Cafe.hdr", "Cafe2.hdr", "Cafe3.hdr",
    "Car.hdr", "Car2.hdr", "Car3.hdr",
    "Cathedral.hdr", "Cathedral2.hdr", "Cathedral3.hdr",
    "Chairs.hdr", "Chairs2.hdr", "Chairs3.hdr",
    "Church.hdr", "Church2.hdr", "Church3.hdr",
    "ClassRoom.hdr", "ClassRoom2.hdr", "ClassRoom3.hdr",
    "Conference.hdr", "Conference2.hdr", "Conference3.hdr",
    "Corner.hdr", "Corner2.hdr", "Corner3.hdr",
    "Couches.hdr", "Couches2.hdr", "Couches3.hdr",
    "Crafts.hdr", "Crafts2.hdr", "Crafts3.hdr",
    "Cupboard.hdr", "Cupboard2.hdr", "Cupboard3.hdr",
    "DarkKnight.hdr", "DarkKnight2.hdr", "DarkKnight3.hdr",
    "Desk.hdr", "Desk2.hdr", "Desk3.hdr",
    "Doll.hdr", "Doll2.hdr", "Doll3.hdr",
    "Door.hdr", "Door2.hdr", "Door3.hdr",
    "Dumpster.hdr", "Dumpster2.hdr", "Dumpster3.hdr",
    "Entrance.hdr", "Entrance2.hdr", "Entrance3.hdr",
    "Fountain.hdr", "Fountain2.hdr", "Fountain3.hdr",
    "Garage.hdr", "Garage2.hdr", "Garage3.hdr",
    "Garden.hdr", "Garden2.hdr", "Garden3.hdr",
    "Gazebo.hdr", "Gazebo2.hdr", "Gazebo3.hdr",
    "Glass.hdr", "Glass2.hdr", "Glass3.hdr",
    "Golf.hdr", "Golf2.hdr", "Golf3.hdr",
    "Gondola.hdr", "Gondola2.hdr", "Gondola3.hdr",
    "Grave.hdr", "Grave2.hdr", "Grave3.hdr",
    "Hall.hdr", "Hall2.hdr", "Hall3.hdr",
    "Hanger.hdr", "Hanger2.hdr", "Hanger3.hdr",
    "Hotel.hdr", "Hotel2.hdr", "Hotel3.hdr",
    "House.hdr", "House2.hdr", "House3.hdr",
    "Kart.hdr", "Kart2.hdr", "Kart3.hdr",
    "Kitchen.hdr", "Kitchen2.hdr", "Kitchen3.hdr",
    "Lake.hdr", "Lake2.hdr", "Lake3.hdr",
    "Library.hdr", "Library2.hdr", "Library3.hdr",
    "LivingRoom.hdr", "LivingRoom2.hdr", "LivingRoom3.hdr",
    "Lobby.hdr", "Lobby2.hdr", "Lobby3.hdr",
    "LockerRoom.hdr", "LockerRoom2.hdr", "LockerRoom3.hdr",
    "Lounge.hdr", "Lounge2.hdr", "Lounge3.hdr",
    "Mall.hdr", "Mall2.hdr", "Mall3.hdr",
    "Market.hdr", "Market2.hdr", "Market3.hdr",
    "Mill.hdr", "Mill2.hdr", "Mill3.hdr",
    "Monument.hdr", "Monument2.hdr", "Monument3.hdr",
    "Motel.hdr", "Motel2.hdr", "Motel3.hdr",
    "Museum.hdr", "Museum2.hdr", "Museum3.hdr",
    "Night.hdr", "Night2.hdr", "Night3.hdr",
    "Office.hdr", "Office2.hdr", "Office3.hdr",
    "Opera.hdr", "Opera2.hdr", "Opera3.hdr",
    "Park.hdr", "Park2.hdr", "Park3.hdr",
    "ParkingLot.hdr", "ParkingLot2.hdr", "ParkingLot3.hdr",
    "Pavillion.hdr", "Pavillion2.hdr", "Pavillion3.hdr",
    "Piano.hdr", "Piano2.hdr", "Piano3.hdr",
    "Plaza.hdr", "Plaza2.hdr", "Plaza3.hdr",
    "Pool.hdr", "Pool2.hdr", "Pool3.hdr",
    "Porch.hdr", "Porch2.hdr", "Porch3.hdr",
    "Portal.hdr", "Portal2.hdr", "Portal3.hdr",
    "Pub.hdr", "Pub2.hdr", "Pub3.hdr",
    "Quarry.hdr", "Quarry2.hdr", "Quarry3.hdr",
    "Rafters.hdr", "Rafters2.hdr", "Rafters3.hdr",
    "Ranch.hdr", "Ranch2.hdr", "Ranch3.hdr",
    "Restaurant.hdr", "Restaurant2.hdr", "Restaurant3.hdr",
    "Rink.hdr", "Rink2.hdr", "Rink3.hdr",
    "Room.hdr", "Room2.hdr", "Room3.hdr",
    "School.hdr", "School2.hdr", "School3.hdr",
    "Shack.hdr", "Shack2.hdr", "Shack3.hdr",
    "Shelves.hdr", "Shelves2.hdr", "Shelves3.hdr",
    "Shop.hdr", "Shop2.hdr", "Shop3.hdr",
    "Shrine.hdr", "Shrine2.hdr", "Shrine3.hdr",
    "Silo.hdr", "Silo2.hdr", "Silo3.hdr",
    "Skylight.hdr", "Skylight2.hdr", "Skylight3.hdr",
    "Stadium.hdr", "Stadium2.hdr", "Stadium3.hdr",
    "Stairs.hdr", "Stairs2.hdr", "Stairs3.hdr",
    "Station.hdr", "Station2.hdr", "Station3.hdr",
    "Store.hdr", "Store2.hdr", "Store3.hdr",
    "Street.hdr", "Street2.hdr", "Street3.hdr",
    "Studio.hdr", "Studio2.hdr", "Studio3.hdr",
    "Sunset.hdr", "Sunset2.hdr", "Sunset3.hdr",
    "Table.hdr", "Table2.hdr", "Table3.hdr",
    "Temple.hdr", "Temple2.hdr", "Temple3.hdr",
    "Theater.hdr", "Theater2.hdr", "Theater3.hdr",
    "Tower.hdr", "Tower2.hdr", "Tower3.hdr",
    "Town.hdr", "Town2.hdr", "Town3.hdr",
    "Train.hdr", "Train2.hdr", "Train3.hdr",
    "Tree.hdr", "Tree2.hdr", "Tree3.hdr",
    "Valley.hdr", "Valley2.hdr", "Valley3.hdr",
    "Village.hdr", "Village2.hdr", "Village3.hdr",
    "Wall.hdr", "Wall2.hdr", "Wall3.hdr",
    "Warehouse.hdr", "Warehouse2.hdr", "Warehouse3.hdr",
    "Waterfall.hdr", "Waterfall2.hdr", "Waterfall3.hdr",
    "Wharf.hdr", "Wharf2.hdr", "Wharf3.hdr",
    "Window.hdr", "Window2.hdr", "Window3.hdr",
    "Yard.hdr", "Yard2.hdr", "Yard3.hdr",
    "Zoo.hdr", "Zoo2.hdr", "Zoo3.hdr",
]

OUTPUT_DIR = "./hdr_images"

def download_file(url, dest_folder):
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
    local_filename = os.path.join(dest_folder, url.split('/')[-1])
    if os.path.exists(local_filename):
        print(f"Уже существует: {local_filename}")
        return
    try:
        with requests.get(url, stream=True, timeout=30, verify=False) as r:
            r.raise_for_status()
            with open(local_filename, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print(f"Сохранён: {local_filename}")
    except Exception as e:
        print(f"Ошибка при скачивании {url}: {e}")

if __name__ == "__main__":
    print(f"Начинаем загрузку {len(FILE_NAMES)} файлов в папку '{OUTPUT_DIR}'...")
    for name in FILE_NAMES:
        url = urljoin(BASE_URL, name)
        download_file(url, OUTPUT_DIR)
    print("Готово.")