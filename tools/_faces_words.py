"""Put the faces tab's wording into strings.json, en.json and fr.json.

Run once; it is kept out of the integration on purpose. The three files are
written from one table here so that a key cannot land in one and not the
others, which is the failure the panel's own tests look for.

**It has already been run, and the three JSON files are now the wording.**
This table is a copy of what they held that morning and nothing keeps the
two in step: running it again would quietly put every key back as it is
here, reverting anything reworded in the files since. If you want it again,
read the three files first and bring this table up to date from them --
or, better, edit the files, which is where the wording actually lives.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "custom_components/imou_vd1_local"

WORDS: "OrderedDict[str, tuple[str, str]]" = OrderedDict(
    [
        ("tab_faces", ("Faces", "Visages")),
        (
            "faces_where",
            (
                "Faces are kept on this machine, under Home Assistant's own "
                "configuration folder, and nothing about them is ever sent "
                "anywhere. Both the photograph and the measurements taken from "
                "it are kept: the photograph so that everybody can be enrolled "
                "again by themselves when the models change, and so that you "
                "can see what you are about to delete.",
                "Les visages sont gardés sur cette machine, dans le dossier de "
                "configuration de Home Assistant, et rien à leur sujet n'est "
                "jamais envoyé ailleurs. La photo et les mesures qui en sont "
                "tirées sont gardées toutes les deux : la photo pour que chacun "
                "puisse être réinscrit tout seul quand les modèles changent, et "
                "pour que vous voyiez ce que vous êtes sur le point d'effacer.",
            ),
        ),
        (
            "faces_models_ready",
            (
                "The models are installed, so a photograph offered here is "
                "measured before it is kept.",
                "Les modèles sont installés : une photo proposée ici est donc "
                "mesurée avant d'être gardée.",
            ),
        ),
        (
            "faces_models_missing",
            (
                "The recognition models are not installed on this machine yet, "
                "so a photograph cannot be checked — and an unchecked "
                "photograph is not kept.",
                "Les modèles de reconnaissance ne sont pas encore installés sur "
                "cette machine : une photo ne peut donc pas être vérifiée — et "
                "une photo non vérifiée n'est pas gardée.",
            ),
        ),
        (
            "faces_models_unreadable",
            (
                "The recognition models are installed but cannot be opened, so "
                "a photograph cannot be checked — and an unchecked photograph "
                "is not kept.",
                "Les modèles de reconnaissance sont installés mais ne peuvent "
                "pas être ouverts : une photo ne peut donc pas être vérifiée — "
                "et une photo non vérifiée n'est pas gardée.",
            ),
        ),
        (
            "faces_not_live",
            (
                "A photograph chosen from a file is not checked for being a "
                "living person: a file is a picture, whoever took it. Only a "
                "face standing at the peephole can be, and that is what the "
                "liveness setting below judges.",
                "Une photo choisie dans un fichier n'est pas vérifiée comme "
                "étant une personne vivante : un fichier est une image, qui "
                "que ce soit qui l'ait prise. Seul un visage devant le judas "
                "peut l'être, et c'est ce que juge le réglage plus bas.",
            ),
        ),
        (
            "faces_wanted",
            (
                "Face the camera, head level, eyes uncovered, in even light, "
                "with nobody else in the picture.",
                "Face à la caméra, tête droite, yeux dégagés, lumière régulière, "
                "et personne d'autre sur l'image.",
            ),
        ),
        ("faces_none", ("Nobody is enrolled yet.", "Personne n'est inscrit pour l'instant.")),
        ("faces_add_person", ("Add a person", "Ajouter une personne")),
        ("faces_name", ("Name", "Nom")),
        ("faces_add", ("Add", "Ajouter")),
        ("faces_photos_one", ("{count} photograph", "{count} photo")),
        ("faces_photos_other", ("{count} photographs", "{count} photos")),
        ("faces_no_photos", ("No photograph yet.", "Aucune photo pour l'instant.")),
        ("faces_add_photo", ("Add a photograph", "Ajouter une photo")),
        ("faces_checking", ("Measuring the photograph…", "Mesure de la photo…")),
        ("faces_photo_kept", ("The photograph was kept.", "La photo a été gardée.")),
        (
            "faces_photo_refused",
            ("This photograph was not kept:", "Cette photo n'a pas été gardée :"),
        ),
        (
            "faces_unreadable_file",
            (
                "This browser could not read that file as a picture.",
                "Ce navigateur n'a pas pu lire ce fichier comme une image.",
            ),
        ),
        (
            "faces_photo_missing",
            ("Picture missing", "Image absente"),
        ),
        ("faces_remove_photo", ("Remove this photograph", "Retirer cette photo")),
        ("faces_remove_person", ("Remove this person", "Retirer cette personne")),
        ("faces_remove", ("Remove", "Retirer")),
        (
            "faces_remove_photo_title",
            ("Remove this photograph?", "Retirer cette photo ?"),
        ),
        (
            "faces_remove_photo_text",
            (
                "The photograph and what was measured from it will be deleted "
                "from this machine. This cannot be undone.",
                "La photo et ce qui en a été mesuré seront effacés de cette "
                "machine. C'est sans retour.",
            ),
        ),
        ("faces_remove_person_title", ("Remove {name}?", "Retirer {name} ?")),
        (
            "faces_remove_person_text_one",
            (
                "{name}, {count} photograph and what was measured from it will "
                "be deleted from this machine. This cannot be undone.",
                "{name}, {count} photo et ce qui en a été mesuré seront effacés "
                "de cette machine. C'est sans retour.",
            ),
        ),
        (
            "faces_remove_person_text_other",
            (
                "{name}, {count} photographs and what was measured from them "
                "will be deleted from this machine. This cannot be undone.",
                "{name}, {count} photos et ce qui en a été mesuré seront effacés "
                "de cette machine. C'est sans retour.",
            ),
        ),
        ("faces_reading", ("{what}: {value}, which has to be {bar}", "{what} : {value}, qui doit être {bar}")),
        (
            "faces_reading_band",
            (
                "{what}: {value}, which has to be between {low} and {high}",
                "{what} : {value}, qui doit être entre {low} et {high}",
            ),
        ),
        (
            "faces_unmeasured",
            (
                "{what} could not be measured on this photograph at all.",
                "{what} n'a pas pu être mesuré du tout sur cette photo.",
            ),
        ),
        # Why the whole gate could not judge, or would not keep.
        (
            "face_why_no_models",
            (
                "The models are not installed, so nothing about this "
                "photograph could be checked. Nothing was kept.",
                "Les modèles ne sont pas installés : rien n'a donc pu être "
                "vérifié sur cette photo. Rien n'a été gardé.",
            ),
        ),
        (
            "face_why_models_unreadable",
            (
                "The models are installed but cannot be opened, so nothing "
                "about this photograph could be checked. Nothing was kept.",
                "Les modèles sont installés mais ne peuvent pas être ouverts : "
                "rien n'a donc pu être vérifié sur cette photo. Rien n'a été "
                "gardé.",
            ),
        ),
        (
            "face_why_engine_failed",
            (
                "The models could not be run on this photograph, so nothing "
                "about it could be checked. Nothing was kept.",
                "Les modèles n'ont pas pu tourner sur cette photo : rien n'a "
                "donc pu y être vérifié. Rien n'a été gardé.",
            ),
        ),
        (
            "face_why_not_an_image",
            ("That file is not a picture.", "Ce fichier n'est pas une image."),
        ),
        (
            "face_why_too_large",
            (
                "That picture is too big to open safely.",
                "Cette image est trop grande pour être ouverte sans risque.",
            ),
        ),
        (
            "face_why_too_small",
            (
                "That picture is too small to hold a face.",
                "Cette image est trop petite pour contenir un visage.",
            ),
        ),
        (
            "face_why_image_too_big",
            (
                "That picture is too heavy to send. Choose a smaller one.",
                "Cette image est trop lourde à envoyer. Choisissez-en une plus "
                "petite.",
            ),
        ),
        (
            "face_why_not_an_id",
            (
                "The page asked about somebody it no longer knows. Reload it.",
                "La page a parlé de quelqu'un qu'elle ne connaît plus. "
                "Rechargez-la.",
            ),
        ),
        ("face_why_name_blank", ("A person needs a name.", "Une personne a besoin d'un nom.")),
        (
            "face_why_name_too_long",
            ("That name is too long.", "Ce nom est trop long."),
        ),
        (
            "face_why_name_unprintable",
            (
                "That name carries characters that cannot be shown.",
                "Ce nom contient des caractères qui ne peuvent pas être "
                "affichés.",
            ),
        ),
        (
            "face_why_too_many_people",
            (
                "As many people are enrolled as this keeps.",
                "Il y a déjà autant de personnes inscrites que cela en garde.",
            ),
        ),
        (
            "face_why_too_many_photos",
            (
                "There are as many photographs of this person as this keeps.",
                "Il y a déjà autant de photos de cette personne que cela en "
                "garde.",
            ),
        ),
        # One per check: what to do about it, and the short name of the
        # reading, for when it could not be taken at all.
        (
            "face_why_one_face",
            (
                "There has to be exactly one face in the photograph — not "
                "none, and nobody standing behind.",
                "Il faut exactement un visage sur la photo — pas zéro, et "
                "personne derrière.",
            ),
        ),
        ("face_check_one_face", ("How many faces there are", "Le nombre de visages")),
        (
            "face_why_in_frame",
            (
                "The face runs off the edge of the photograph. Frame the whole "
                "head.",
                "Le visage dépasse du bord de la photo. Cadrez toute la tête.",
            ),
        ),
        (
            "face_check_in_frame",
            ("Whether the whole face is in the picture", "Si tout le visage est sur l'image"),
        ),
        (
            "face_why_size",
            (
                "The face is too small to read. Come closer, or use a "
                "photograph taken closer.",
                "Le visage est trop petit pour être lu. Approchez-vous, ou "
                "prenez une photo de plus près.",
            ),
        ),
        ("face_check_size", ("How wide the face is", "La largeur du visage")),
        (
            "face_why_turn",
            (
                "The head is turned too far to one side. Face the camera.",
                "La tête est trop tournée. Mettez-vous face à la caméra.",
            ),
        ),
        (
            "face_check_turn",
            ("How far the head is turned", "De combien la tête est tournée"),
        ),
        (
            "face_why_tilt",
            (
                "The head is leaning too far. Hold it level.",
                "La tête penche trop. Tenez-la droite.",
            ),
        ),
        ("face_check_tilt", ("How far the head leans", "De combien la tête penche")),
        (
            "face_why_sharp",
            (
                "The face is blurred. Hold still, and choose a photograph in "
                "focus.",
                "Le visage est flou. Ne bougez pas, et choisissez une photo "
                "nette.",
            ),
        ),
        ("face_check_sharp", ("How sharp the face is", "La netteté du visage")),
        (
            "face_why_lit",
            (
                "The face is too dark or too bright. Light it better and try "
                "again.",
                "Le visage est trop sombre ou trop clair. Éclairez-le mieux et "
                "réessayez.",
            ),
        ),
        ("face_check_lit", ("How light the face is", "La clarté du visage")),
        (
            "face_why_even",
            (
                "The face is lit from one side only. Put some light on the "
                "other side.",
                "Le visage n'est éclairé que d'un côté. Mettez un peu de "
                "lumière de l'autre côté.",
            ),
        ),
        (
            "face_check_even",
            ("How evenly the light falls", "La régularité de la lumière"),
        ),
        (
            "face_why_eyes",
            (
                "The eyes cannot be made out. Take off dark glasses, and "
                "anything shadowing them.",
                "Les yeux ne se distinguent pas. Enlevez les lunettes sombres, "
                "et ce qui les ombrage.",
            ),
        ),
        (
            "face_check_eyes",
            ("How much can be seen of the eyes", "Ce qu'on voit des yeux"),
        ),
        (
            "face_why_mouth",
            (
                "The mouth cannot be made out. Take off a mask or a scarf.",
                "La bouche ne se distingue pas. Enlevez un masque ou une "
                "écharpe.",
            ),
        ),
        (
            "face_check_mouth",
            ("How much can be seen of the mouth", "Ce qu'on voit de la bouche"),
        ),
        (
            "face_why_agrees",
            (
                "This does not look like the person already enrolled under "
                "that name. Add it to the right person, or take it again.",
                "Cela ne ressemble pas à la personne déjà inscrite sous ce nom. "
                "Mettez-la sur la bonne personne, ou reprenez-la.",
            ),
        ),
        (
            "face_check_agrees",
            (
                "How much it resembles the same person",
                "La ressemblance avec la même personne",
            ),
        ),
    ]
)


def put(path: Path, column: int) -> None:
    text = path.read_text(encoding="utf-8")
    words = json.loads(text)
    panel = words["panel"]
    for key, pair in WORDS.items():
        panel[key] = pair[column]
    path.write_text(
        json.dumps(words, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    put(BASE / "strings.json", 0)
    put(BASE / "translations/en.json", 0)
    put(BASE / "translations/fr.json", 1)
    print(f"{len(WORDS)} keys written")
