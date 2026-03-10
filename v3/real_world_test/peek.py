import csv
# Swiggy dataset
print('=== SWIGGY DATASET ===')
with open('real_world_test/swiggy_kaggle/swiggy.csv', encoding='utf-8', errors='replace') as f:
    reader = csv.DictReader(f)
    print('Columns:', reader.fieldnames)
    for i, r in enumerate(reader):
        if i >= 5:
            break
        print(r)

print()
print('=== ZOMATO MENU DATASET ===')
with open('real_world_test/zomato_menu_kaggle/cleaned_zomato_menus.csv', encoding='utf-8', errors='replace') as f:
    reader = csv.DictReader(f)
    print('Columns:', reader.fieldnames)
    for i, r in enumerate(reader):
        if i >= 5:
            break
        print(r)
