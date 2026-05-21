import os
import random
import json

REAL_MOVIES = [
    (1, "Toy Story (1995)", "Animation|Children|Comedy"),
    (2, "Jumanji (1995)", "Adventure|Children|Fantasy"),
    (3, "Grumpier Old Men (1995)", "Comedy|Romance"),
    (4, "Waiting to Exhale (1995)", "Comedy|Drama|Romance"),
    (5, "Father of the Bride Part II (1995)", "Comedy"),
    (6, "Heat (1995)", "Action|Crime|Thriller"),
    (7, "Sabrina (1995)", "Comedy|Romance"),
    (8, "Tom and Huck (1995)", "Adventure|Children"),
    (9, "Sudden Death (1995)", "Action"),
    (10, "GoldenEye (1995)", "Action|Adventure|Thriller"),
    (11, "American President, The (1995)", "Comedy|Drama|Romance"),
    (12, "Dracula: Dead and Loving It (1995)", "Comedy|Horror"),
    (13, "Balto (1995)", "Animation|Children"),
    (14, "Nixon (1995)", "Drama"),
    (15, "Casino (1995)", "Crime|Drama"),
    (16, "Sense and Sensibility (1995)", "Drama|Romance"),
    (17, "Four Rooms (1995)", "Comedy"),
    (18, "Ace Ventura: When Nature Calls (1995)", "Comedy"),
    (19, "Money Train (1995)", "Action|Comedy|Crime|Thriller"),
    (20, "Get Shorty (1995)", "Comedy|Crime|Thriller"),
    (21, "Copycat (1995)", "Crime|Drama|Horror|Mystery|Thriller"),
    (22, "Assassins (1995)", "Action|Crime|Thriller"),
    (23, "Powder (1995)", "Drama|Sci-Fi"),
    (24, "Leaving Las Vegas (1995)", "Drama|Romance"),
    (25, "Othello (1995)", "Drama"),
    (26, "Now and Then (1995)", "Drama"),
    (27, "Persuasion (1995)", "Drama|Romance"),
    (28, "City of Lost Children, The (1995)", "Adventure|Drama|Fantasy|Sci-Fi"),
    (29, "Shanghai Triad (1995)", "Drama"),
    (30, "Dangerous Minds (1995)", "Drama"),
    (31, "Twelve Monkeys (1995)", "Drama|Sci-Fi"),
    (32, "Wings of Courage (1995)", "Drama|Romance"),
    (33, "Babe (1995)", "Children|Drama"),
    (34, "Carrington (1995)", "Drama|Romance"),
    (35, "Dead Man Walking (1995)", "Crime|Drama"),
    (36, "Across the Sea of Time (1995)", "Documentary"),
    (37, "It Takes Two (1995)", "Comedy"),
    (38, "Clueless (1995)", "Comedy|Romance"),
    (39, "Cry, the Beloved Country (1995)", "Drama"),
    (40, "Richard III (1995)", "Drama|War"),
    (41, "Dead Presidents (1995)", "Action|Crime|Drama"),
    (42, "Search and Destroy (1995)", "Action|Comedy|Drama"),
    (43, "To Wong Foo, Thanks for Everything! (1995)", "Comedy|Drama"),
    (44, "1952, A (1995)", "Documentary"),
    (45, "Kicking and Screaming (1995)", "Comedy|Drama"),
    (46, "Mighty Aphrodite (1995)", "Comedy|Drama|Romance"),
    (47, "Lamerica (1994)", "Adventure|Drama"),
    (48, "Land and Freedom (1995)", "Drama|War"),
    (49, "Seven (1995)", "Crime|Thriller"),
    (50, "Usual Suspects, The (1995)", "Crime|Thriller"),
    (51, "Mighty Morphin Power Rangers: The Movie (1995)", "Action|Children"),
    (52, "Sword in the Stone, The (1963)", "Animation|Children|Fantasy"),
    (53, "Alice in Wonderland (1951)", "Animation|Children|Fantasy"),
    (54, "Beauty and the Beast (1991)", "Animation|Children|Fantasy|Musical|Romance"),
    (55, "Aladdin (1992)", "Animation|Children|Comedy|Musical|Romance"),
    (56, "Lion King, The (1994)", "Animation|Children|Musical"),
    (57, "Pocahontas (1995)", "Animation|Children|Musical|Romance"),
    (58, "Toy Story 2 (1999)", "Animation|Children|Comedy"),
    (59, "Monsters, Inc. (2001)", "Animation|Children|Comedy"),
    (60, "Finding Nemo (2003)", "Animation|Children|Comedy"),
    (61, "Incredibles, The (2004)", "Animation|Children|Action"),
    (62, "Ratatouille (2007)", "Animation|Children|Comedy"),
    (63, "WALL-E (2008)", "Animation|Children|Sci-Fi"),
    (64, "Up (2009)", "Animation|Children|Drama"),
    (65, "The Matrix (1999)", "Action|Sci-Fi"),
    (66, "Fight Club (1999)", "Action|Drama|Thriller"),
    (67, "Pulp Fiction (1994)", "Crime|Drama"),
    (68, "Forrest Gump (1994)", "Comedy|Drama|Romance|War"),
    (69, "Shawshank Redemption, The (1994)", "Drama"),
    (70, "Silence of the Lambs, The (1991)", "Drama|Thriller"),
    (71, "Jurassic Park (1993)", "Action|Adventure|Sci-Fi"),
    (72, "Schindler's List (1993)", "Drama|War"),
    (73, "Terminator 2: Judgment Day (1991)", "Action|Sci-Fi"),
    (74, "Star Wars: Episode IV - A New Hope (1977)", "Action|Adventure|Sci-Fi"),
    (75, "Star Wars: Episode V - The Empire Strikes Back (1980)", "Action|Adventure|Sci-Fi"),
    (76, "Star Wars: Episode VI - Return of the Jedi (1983)", "Action|Adventure|Sci-Fi"),
    (77, "Raiders of the Lost Ark (1981)", "Action|Adventure"),
    (78, "Indiana Jones and the Last Crusade (1989)", "Action|Adventure"),
    (79, "Back to the Future (1985)", "Comedy|Sci-Fi"),
    (80, "E.T. the Extra-Terrestrial (1982)", "Children|Drama|Sci-Fi"),
    (81, "The Godfather (1972)", "Crime|Drama"),
    (82, "The Godfather: Part II (1974)", "Crime|Drama"),
    (83, "Goodfellas (1990)", "Crime|Drama"),
    (84, "One Flew Over the Cuckoo's Nest (1975)", "Drama"),
    (85, "Taxi Driver (1976)", "Crime|Drama"),
    (86, "Apocalypse Now (1979)", "Action|Drama|War"),
    (87, "Alien (1979)", "Horror|Sci-Fi"),
    (88, "Aliens (1986)", "Action|Horror|Sci-Fi"),
    (89, "Blade Runner (1982)", "Action|Sci-Fi|Thriller"),
    (90, "Die Hard (1988)", "Action|Thriller"),
    (91, "Lethal Weapon (1987)", "Action|Comedy|Crime"),
    (92, "The Shining (1980)", "Horror"),
    (93, "Psycho (1960)", "Horror|Thriller"),
    (94, "Rear Window (1954)", "Mystery|Thriller"),
    (95, "Vertigo (1958)", "Drama|Romance|Thriller"),
    (96, "North by Northwest (1959)", "Adventure|Thriller"),
    (97, "Casablanca (1942)", "Drama|Romance"),
    (98, "Gone with the Wind (1939)", "Drama|Romance|War"),
    (99, "Citizen Kane (1941)", "Drama"),
    (100, "The Wizard of Oz (1939)", "Adventure|Children|Fantasy|Musical"),
    (101, "It's a Wonderful Life (1946)", "Drama"),
    (102, "2001: A Space Odyssey (1968)", "Drama|Sci-Fi"),
    (103, "A Clockwork Orange (1971)", "Crime|Drama|Sci-Fi"),
    (104, "Full Metal Jacket (1987)", "Drama|War"),
    (105, "The Dark Knight (2008)", "Action|Crime|Drama"),
    (106, "Inception (2010)", "Action|Sci-Fi|Thriller"),
    (107, "Interstellar (2014)", "Drama|Sci-Fi"),
    (108, "Gladiator (2000)", "Action|Adventure|Drama"),
    (109, "The Lord of the Rings: The Fellowship of the Ring (2001)", "Action|Adventure|Fantasy"),
    (110, "The Lord of the Rings: The Two Towers (2002)", "Action|Adventure|Fantasy"),
    (111, "The Lord of the Rings: The Return of the King (2003)", "Action|Adventure|Fantasy"),
    (112, "Harry Potter and the Sorcerer's Stone (2001)", "Adventure|Children|Fantasy"),
    (113, "Harry Potter and the Chamber of Secrets (2002)", "Adventure|Children|Fantasy"),
    (114, "Harry Potter and the Prisoner of Azkaban (2004)", "Adventure|Children|Fantasy"),
    (115, "Titanic (1997)", "Drama|Romance"),
    (116, "Avatar (2009)", "Action|Adventure|Sci-Fi"),
    (117, "Braveheart (1995)", "Action|Drama|War"),
    (118, "Saving Private Ryan (1998)", "Action|Drama|War"),
    (119, "The Green Mile (1999)", "Crime|Drama"),
    (120, "The Sixth Sense (1999)", "Drama|Horror|Mystery"),
    (121, "The Truman Show (1998)", "Comedy|Drama"),
    (122, "The Lion King 2: Simba's Pride (1998)", "Animation|Children|Musical|Romance"),
    (123, "Mulan (1998)", "Animation|Children|Musical"),
    (124, "Tarzan (1999)", "Animation|Children|Adventure"),
    (125, "The Bourne Identity (2002)", "Action|Thriller"),
    (126, "The Bourne Supremacy (2004)", "Action|Thriller"),
    (127, "The Bourne Ultimatum (2007)", "Action|Thriller"),
    (128, "Mission: Impossible (1996)", "Action|Adventure|Thriller"),
    (129, "Mission: Impossible II (2000)", "Action|Adventure|Thriller"),
    (130, "Mission: Impossible III (2006)", "Action|Adventure|Thriller"),
    (131, "The Departed (2006)", "Crime|Drama|Thriller"),
    (132, "The Prestige (2006)", "Drama|Mystery|Sci-Fi|Thriller"),
    (133, "The Notebook (2004)", "Drama|Romance"),
    (134, "Eternal Sunshine of the Spotless Mind (2004)", "Drama|Romance|Sci-Fi"),
    (135, "The Grand Budapest Hotel (2014)", "Adventure|Comedy|Drama"),
    (136, "Mad Max: Fury Road (2015)", "Action|Adventure|Sci-Fi"),
    (137, "La La Land (2016)", "Comedy|Drama|Musical|Romance"),
    (138, "Get Out (2017)", "Horror|Mystery|Thriller"),
    (139, "Parasite (2019)", "Comedy|Drama|Thriller"),
    (140, "Everything Everywhere All at Once (2022)", "Action|Adventure|Comedy|Sci-Fi"),
    (141, "Oppenheimer (2023)", "Drama|History|Thriller"),
    (142, "Barbie (2023)", "Adventure|Comedy|Fantasy"),
    (143, "A Beautiful Mind (2001)", "Drama|Romance"),
    (144, "The Pianist (2002)", "Drama|War"),
    (145, "Million Dollar Baby (2004)", "Drama"),
    (146, "Slumdog Millionaire (2008)", "Comedy|Drama|Romance"),
    (147, "The King's Speech (2010)", "Drama"),
    (148, "12 Years a Slave (2013)", "Drama"),
    (149, "Whiplash (2014)", "Drama"),
    (150, "Spotlight (2015)", "Drama|Thriller"),
]

GENRES_POOL = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]


def generate_synthetic_ratings(num_users=6040, num_movies=150, avg_ratings_per_user=100, seed=42):
    rng = random.Random(seed)
    ratings = []

    for user_id in range(1, num_users + 1):
        num = min(num_movies, max(20, int(rng.gauss(avg_ratings_per_user, 30))))
        movie_ids = rng.sample(range(1, num_movies + 1), num)

        for movie_id in movie_ids:
            # Generate skewed distribution - more high ratings
            rating = rng.choices(
                [1, 2, 3, 4, 5],
                weights=[5, 10, 25, 35, 25],
                k=1
            )[0]
            timestamp = rng.randint(788918400, 1704067200)  # 1995-2024
            ratings.append(f"{user_id}::{movie_id}::{rating}::{timestamp}")

    return ratings


def create_real_dataset():
    import os
    d = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ml-1m")
    os.makedirs(d, exist_ok=True)

    movies_path = os.path.join(d, "movies.dat")
    with open(movies_path, "w", encoding="ISO-8859-1") as f:
        for mid, title, genres in REAL_MOVIES:
            f.write(f"{mid}::{title}::{genres}\n")
    print(f"Saved {len(REAL_MOVIES)} real movies to {movies_path}")

    ratings_path = os.path.join(d, "ratings.dat")
    ratings = generate_synthetic_ratings(num_users=500, num_movies=150, avg_ratings_per_user=80)
    with open(ratings_path, "w") as f:
        for r in ratings:
            f.write(r + "\n")
    print(f"Saved {len(ratings)} ratings to {ratings_path}")

    users_path = os.path.join(d, "users.dat")
    rng = random.Random(42)
    with open(users_path, "w") as f:
        for uid in range(1, 501):
            gender = rng.choice(["M", "F"])
            age = rng.choice([1, 18, 25, 35, 45, 50, 56])
            occupation = rng.randint(0, 20)
            zip_code = f"{rng.randint(10000, 99999)}"
            f.write(f"{uid}::{gender}::{age}::{occupation}::{zip_code}\n")
    print(f"Saved 500 users to {users_path}")

    return d


if __name__ == "__main__":
    create_real_dataset()
